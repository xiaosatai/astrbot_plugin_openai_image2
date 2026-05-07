import asyncio
import base64
import json
import mimetypes
import re
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

import astrbot.api.message_components as Comp
from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star, StarTools
from astrbot.core.agent.tool import FunctionTool
from astrbot.core import AstrBotConfig
from astrbot.core.provider.entities import LLMResponse


PLUGIN_NAME = "astrbot_plugin_openai_image2"
MULTISTEP_EXTRA_KEY = f"{PLUGIN_NAME}:multistep_image_request"
IMAGE2_TOOL_USED_EXTRA_KEY = f"{PLUGIN_NAME}:image2_tool_used"
DEFAULT_TEXT_COMMANDS = ["/img"]
DEFAULT_IMAGE_COMMANDS = ["/img2img"]
DEFAULT_MIXED_COMMANDS = ["/imgmix"]
DEFAULT_EDIT_COMMANDS = ["/imgedit"]
DEFAULT_MODE_COMMANDS = ["/imgmode"]
DEFAULT_SIZE = "auto"
DEFAULT_QUALITY = "auto"
DEFAULT_RESPONSE_FORMAT = "auto"
DEFAULT_N = 1
DEFAULT_MODEL = "gpt-image-1"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT = 180.0
DEFAULT_MODE_TIMEOUT = 300
DEFAULT_MAX_INPUT_IMAGES = 8
DEFAULT_LLM_PREVIEW_CHARS = 240
MAX_IMAGE_BYTES = 25 * 1024 * 1024

MODE_LABELS: dict[str, str] = {
    "txt2img": "文生图",
    "miximg": "文加图",
    "img2img": "图生图",
    "edit": "局部编辑",
}
MODE_ALIASES = {
    "文生图": "txt2img",
    "文加图": "miximg",
    "文图": "miximg",
    "文+图": "miximg",
    "miximg": "miximg",
    "图生图": "img2img",
    "局部编辑": "edit",
    "编辑": "edit",
    "txt2img": "txt2img",
    "img2img": "img2img",
    "edit": "edit",
}
IMAGE_MIME_PREFIX = "image/"
CONTROL_WORDS = {"开始", "清空", "取消"}
COMMAND_FLAGS = {
    "model": "model",
    "size": "size",
    "quality": "quality",
    "n": "n",
    "response-format": "response_format",
    "response_format": "response_format",
    "background": "background",
}
BOOLEAN_COMMAND_FLAGS = {
    "optimize": "optimize",
    "no-optimize": "no_optimize",
}


@dataclass
class ImageSource:
    kind: Literal["url", "path", "file_uri", "raw_base64"]
    value: str
    name: str = ""


@dataclass
class LoadedImage:
    data: bytes
    mime_type: str
    filename: str


@dataclass
class InputSession:
    mode: Literal["txt2img", "miximg", "img2img", "edit"] = "txt2img"
    prompt_parts: list[str] = field(default_factory=list)
    images: list[ImageSource] = field(default_factory=list)
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)

    def touch(self) -> None:
        self.updated_at = time.monotonic()

    @property
    def prompt(self) -> str:
        return "\n".join(part for part in self.prompt_parts if part).strip()

    def clear(self) -> None:
        self.prompt_parts.clear()
        self.images.clear()
        self.touch()


class OpenAIImage2Plugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.conf = config
        self.client: httpx.AsyncClient | None = None
        self.sessions: dict[str, InputSession] = {}
        self.active_generations: dict[str, float] = {}
        self.llm_tool: OpenAIImageGenerationTool | None = None
        data_dir = StarTools.get_data_dir(PLUGIN_NAME)
        self.data_dir = Path(data_dir)

    async def initialize(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_client()
        self._register_llm_tool()

    async def terminate(self):
        self.sessions.clear()
        self.active_generations.clear()
        self._unregister_llm_tool()
        if self.client is not None:
            await self.client.aclose()
            self.client = None

    def _register_llm_tool(self) -> None:
        if not bool(self.conf.get("natural_language_trigger_enabled", True)):
            return
        if self.llm_tool is not None:
            return
        self.llm_tool = OpenAIImageGenerationTool(self)
        try:
            add_llm_tools = getattr(self.context, "add_llm_tools", None)
            if callable(add_llm_tools):
                add_llm_tools([self.llm_tool])
                logger.info("OpenAI Image 2 自然语言生图工具已注册。")
                return

            provider_manager = getattr(self.context, "provider_manager", None)
            llm_tools = getattr(provider_manager, "llm_tools", None)
            func_list = getattr(llm_tools, "func_list", None)
            if isinstance(func_list, list):
                func_list.append(self.llm_tool)
                logger.info("OpenAI Image 2 自然语言生图工具已通过兼容方式注册。")
                return

            logger.warning("当前 AstrBot 版本未暴露 LLM 工具注册接口，自然语言触发不可用。")
            self.llm_tool = None
        except Exception:
            logger.warning("OpenAI Image 2 自然语言生图工具注册失败。", exc_info=True)
            self.llm_tool = None

    def _unregister_llm_tool(self) -> None:
        if self.llm_tool is None:
            return
        tool = self.llm_tool
        self.llm_tool = None
        try:
            remove_llm_tool = getattr(self.context, "remove_llm_tool", None)
            if callable(remove_llm_tool):
                remove_llm_tool(tool.name)
                return

            remove_llm_tools = getattr(self.context, "remove_llm_tools", None)
            if callable(remove_llm_tools):
                remove_llm_tools([tool.name])
                return

            provider_manager = getattr(self.context, "provider_manager", None)
            llm_tools = getattr(provider_manager, "llm_tools", None)
            func_list = getattr(llm_tools, "func_list", None)
            if isinstance(func_list, list):
                func_list[:] = [item for item in func_list if item is not tool]
        except Exception:
            logger.debug("OpenAI Image 2 自然语言生图工具注销失败。", exc_info=True)

    @filter.event_message_type(filter.EventMessageType.ALL, priority=5)
    async def on_message(self, event: AstrMessageEvent):
        text = self._extract_message_text(event)
        session_key = self._session_key(event)
        expired = self._cleanup_expired_sessions()
        command = self._match_command(text)

        if session_key in expired and text in CONTROL_WORDS:
            await event.send(event.plain_result("输入模式已超时，请重新发送命令进入。"))
            event.stop_event()
            return

        if session_key in self.sessions:
            if command is None and text.startswith("/"):
                return
            if command is not None:
                self.sessions.pop(session_key, None)
            else:
                handled = await self._handle_active_session(event, text, session_key)
                if handled:
                    event.stop_event()
                    return

        if command is None:
            handled = await self._handle_natural_language_request(event, text)
            if handled:
                event.stop_event()
            return

        command_type, trigger = command
        raw_args = text[len(trigger) :].strip()

        try:
            if command_type == "mode":
                await self._enter_input_mode(event, session_key, raw_args)
            else:
                await self._run_direct_command(event, command_type, trigger, raw_args)
        except Exception as exc:
            logger.error("OpenAI Image 2 插件处理消息失败", exc_info=True)
            await event.send(event.plain_result(f"处理失败：{exc}"))

        event.stop_event()

    async def _handle_natural_language_request(
        self, event: AstrMessageEvent, text: str
    ) -> bool:
        if not bool(self.conf.get("natural_language_trigger_enabled", True)):
            return False
        if not bool(self.conf.get("natural_language_direct_route_enabled", True)):
            return False
        if not text or text.startswith("/"):
            return False
        if self._is_non_generation_image_request(text, event):
            logger.info("自然语言消息不是生图意图，放行给后续处理: text=%s", text[:200])
            return False
        if bool(self.conf.get("natural_language_multistep_passthrough_enabled", True)):
            if self._should_passthrough_for_llm_planning(text):
                logger.info("自然语言生图放行给 LLM 多步处理: text=%s", text[:200])
                event.set_extra(
                    MULTISTEP_EXTRA_KEY,
                    {
                        "text": text,
                        "mode": self._infer_natural_language_mode(text, event),
                        "images": len(self._collect_image_sources(event)),
                    },
                )
                return False
        if not self._is_likely_image_request(text, event):
            return False

        mode = self._infer_natural_language_mode(text, event)
        prompt = self._normalize_natural_language_prompt(text, mode)
        image_sources = self._collect_image_sources(event)
        logger.info(
            "自然语言生图命中: mode=%s prompt_chars=%s images=%s text=%s",
            mode,
            len(prompt),
            len(image_sources),
            text[:200],
        )
        try:
            await self._run_generation(
                event=event,
                mode=mode,
                prompt=prompt,
                image_sources=image_sources,
                overrides={},
            )
        except Exception as exc:
            logger.error("OpenAI Image 2 自然语言生图失败", exc_info=True)
            await event.send(event.plain_result(f"生成失败：{exc}"))
        return True

    @filter.on_using_llm_tool()
    async def on_using_llm_tool(
        self,
        event: AstrMessageEvent,
        tool: Any,
        tool_args: dict | None,
    ) -> None:
        if getattr(tool, "name", "") == "openai_image_generation":
            event.set_extra(IMAGE2_TOOL_USED_EXTRA_KEY, True)

    @filter.on_llm_response()
    async def on_llm_response(
        self,
        event: AstrMessageEvent,
        llm_response: LLMResponse,
    ) -> None:
        marker = event.get_extra(MULTISTEP_EXTRA_KEY)
        if not marker:
            return
        if event.get_extra(IMAGE2_TOOL_USED_EXTRA_KEY):
            return
        if not bool(self.conf.get("natural_language_multistep_fallback_enabled", True)):
            return

        response_text = (llm_response.completion_text or "").strip()
        if not response_text:
            return

        prompt = self._extract_prompt_from_llm_response(response_text)
        if not prompt:
            prompt = str(marker.get("text") or "").strip()
        if not prompt:
            return

        mode = marker.get("mode")
        if mode not in MODE_LABELS:
            mode = self._infer_natural_language_mode(str(marker.get("text") or ""), event)

        logger.info(
            "多步生图兜底改用 image2: mode=%s prompt_chars=%s",
            mode,
            len(prompt),
        )
        try:
            await event.send(event.plain_result("已整理好信息，正在调用 image2 生成图片，请稍候..."))
            await self._run_generation(
                event=event,
                mode=mode,
                prompt=prompt,
                image_sources=self._collect_image_sources(event),
                overrides={},
            )
            llm_response.completion_text = ""
            event.stop_event()
        except Exception as exc:
            logger.error("OpenAI Image 2 多步生图兜底失败", exc_info=True)
            llm_response.completion_text = f"image2 生成失败：{exc}"

    def _extract_message_text(self, event: AstrMessageEvent) -> str:
        plain_components = [
            comp for comp in event.get_messages() if isinstance(comp, Comp.Plain)
        ]
        if plain_components:
            return " ".join(
                comp.text.strip() for comp in plain_components if getattr(comp, "text", "")
            ).strip()
        return getattr(event, "message_str", "").strip()

    def _session_key(self, event: AstrMessageEvent) -> str:
        origin = getattr(event, "unified_msg_origin", "") or "default"
        sender_id = event.get_sender_id()
        return f"{origin}:{sender_id}"

    def _cleanup_expired_sessions(self) -> set[str]:
        now = time.monotonic()
        timeout_seconds = int(self.conf.get("mode_timeout_seconds", DEFAULT_MODE_TIMEOUT))
        expired_keys: set[str] = set()
        for key, session in list(self.sessions.items()):
            if now - session.updated_at > timeout_seconds:
                expired_keys.add(key)
                self.sessions.pop(key, None)
        return expired_keys

    def _match_command(
        self, text: str
    ) -> tuple[Literal["txt2img", "miximg", "img2img", "edit", "mode"], str] | None:
        if not text:
            return None
        token = text.split(maxsplit=1)[0]
        command_map: list[
            tuple[list[str], Literal["txt2img", "miximg", "img2img", "edit", "mode"]]
        ] = [
            (self._config_list("text_to_image_commands", DEFAULT_TEXT_COMMANDS), "txt2img"),
            (self._config_list("mixed_image_commands", DEFAULT_MIXED_COMMANDS), "miximg"),
            (self._config_list("image_to_image_commands", DEFAULT_IMAGE_COMMANDS), "img2img"),
            (self._config_list("image_edit_commands", DEFAULT_EDIT_COMMANDS), "edit"),
            (self._config_list("input_mode_commands", DEFAULT_MODE_COMMANDS), "mode"),
        ]
        for aliases, mode in command_map:
            if token in aliases:
                return mode, token
        return None

    async def _enter_input_mode(
        self, event: AstrMessageEvent, session_key: str, raw_args: str
    ) -> None:
        session = InputSession()
        initial_mode, remainder = self._extract_mode_hint(raw_args)
        if initial_mode is not None:
            session.mode = initial_mode
        if remainder:
            session.prompt_parts.append(remainder)
        initial_images = self._collect_image_sources(event)
        if initial_images:
            session.images.extend(initial_images[: self._max_input_images()])
            if session.mode == "txt2img":
                session.mode = "miximg"
        session.touch()
        self.sessions[session_key] = session

        lines = [
            f"已进入输入模式，当前模式：{MODE_LABELS[session.mode]}。",
            f"已收集文本：{1 if session.prompt else 0} 段，图片：{len(session.images)} 张。",
            "继续发送文本或图片即可追加内容。",
            "控制词：开始 / 清空 / 取消 / 模式 文生图 / 模式 文加图 / 模式 图生图 / 模式 局部编辑",
        ]
        await event.send(event.plain_result("\n".join(lines)))

    async def _handle_active_session(
        self, event: AstrMessageEvent, text: str, session_key: str
    ) -> bool:
        session = self.sessions.get(session_key)
        if session is None:
            return False

        trimmed = text.strip()
        if trimmed == "取消":
            self.sessions.pop(session_key, None)
            await event.send(event.plain_result("已退出输入模式。"))
            return True

        if trimmed == "清空":
            session.clear()
            await event.send(
                event.plain_result(f"已清空当前输入模式内容，模式仍为：{MODE_LABELS[session.mode]}。")
            )
            return True

        if trimmed.startswith("模式"):
            target_mode = self._parse_mode_switch(trimmed)
            if target_mode is None:
                await event.send(
                    event.plain_result("模式切换失败，请使用：模式 文生图 / 模式 文加图 / 模式 图生图 / 模式 局部编辑")
                )
                return True
            session.mode = target_mode
            session.touch()
            await event.send(
                event.plain_result(
                    f"已切换到：{MODE_LABELS[target_mode]}。\n当前已收集文本：{1 if session.prompt else 0} 段，图片：{len(session.images)} 张。"
                )
            )
            return True

        if trimmed == "开始":
            # Exit input mode before generation begins so later messages
            # won't be appended while the image request is still running.
            mode = session.mode
            prompt = session.prompt
            image_sources = list(session.images)
            self.sessions.pop(session_key, None)
            await self._run_generation(
                event=event,
                mode=mode,
                prompt=prompt,
                image_sources=image_sources,
                overrides={},
            )
            return True

        collected_images = self._collect_image_sources(event)
        if trimmed:
            session.prompt_parts.append(trimmed)
        if collected_images:
            remaining = max(self._max_input_images() - len(session.images), 0)
            session.images.extend(collected_images[:remaining])
            if session.images and session.mode == "txt2img":
                session.mode = "miximg"
        session.touch()

        await event.send(event.plain_result(self._build_session_summary(session)))
        return True

    def _build_session_summary(self, session: InputSession) -> str:
        preview = session.prompt or "无"
        if len(preview) > 120:
            preview = preview[:117] + "..."
        return (
            f"已更新输入模式。\n"
            f"当前模式：{MODE_LABELS[session.mode]}\n"
            f"文本：{preview}\n"
            f"图片：{len(session.images)} 张\n"
            f"发送“开始”执行，发送“取消”退出。"
        )

    async def _run_direct_command(
        self,
        event: AstrMessageEvent,
        mode: Literal["txt2img", "miximg", "img2img", "edit"],
        trigger: str,
        raw_args: str,
    ) -> None:
        prompt, overrides = self._parse_command_args(raw_args)
        if overrides.get("help"):
            await event.send(event.plain_result(self._command_help(trigger, mode)))
            return
        image_sources = self._collect_image_sources(event)
        await self._run_generation(
            event=event,
            mode=mode,
            prompt=prompt,
            image_sources=image_sources,
            overrides=overrides,
        )

    async def run_llm_tool_generation(
        self,
        event: AstrMessageEvent,
        mode: Literal["txt2img", "miximg", "img2img", "edit"],
        prompt: str,
        overrides: dict[str, Any],
    ) -> str:
        image_sources = self._collect_image_sources(event)
        await self._run_generation(
            event=event,
            mode=mode,
            prompt=prompt,
            image_sources=image_sources,
            overrides=overrides,
        )
        return "已提交图片生成请求，生成结果会直接发送到当前会话。"

    async def _run_generation(
        self,
        event: AstrMessageEvent,
        mode: Literal["txt2img", "miximg", "img2img", "edit"],
        prompt: str,
        image_sources: list[ImageSource],
        overrides: dict[str, Any],
    ) -> None:
        session_key = self._session_key(event)
        if session_key in self.active_generations:
            await event.send(
                event.plain_result("当前会话已有绘图任务正在执行，请等待上一张完成后再发起新的请求。")
            )
            return

        config_error = self._validate_base_config()
        if config_error:
            await event.send(event.plain_result(config_error))
            return

        if not prompt:
            await event.send(event.plain_result(f"缺少提示词。{self._command_help_for_mode(mode)}"))
            return

        optimization_used = False
        prompt, optimization_used = await self._maybe_optimize_prompt(
            event, prompt, mode, overrides
        )

        image_sources = image_sources[: self._max_input_images()]
        if mode in {"miximg", "img2img"} and not image_sources:
            await event.send(event.plain_result("图生图至少需要附带 1 张参考图。"))
            return
        if mode == "edit" and len(image_sources) < 2:
            await event.send(
                event.plain_result(
                    "局部编辑至少需要 2 张图：第 1 张原图，第 2 张 mask。"
                )
            )
            return

        try:
            loaded_images = await self._load_images(image_sources)
        except Exception as exc:
            await event.send(event.plain_result(f"读取输入图片失败：{exc}"))
            return

        if self.conf.get("send_progress_notice", True):
            await event.send(
                event.plain_result(f"正在执行{MODE_LABELS[mode]}，请稍候...")
            )

        self.active_generations[session_key] = time.monotonic()
        start = time.perf_counter()
        try:
            if mode == "edit":
                images = await self._request_image_edit(
                    prompt, loaded_images, overrides, use_mask=True
                )
            elif mode == "miximg":
                if self._mix_route() == "generations":
                    images = await self._request_generation_with_reference_images(
                        prompt, loaded_images, overrides
                    )
                else:
                    images = await self._request_image_edit(
                        prompt, loaded_images, overrides, use_mask=False
                    )
            elif mode == "img2img":
                images = await self._request_image_edit(
                    prompt, loaded_images, overrides, use_mask=False
                )
            else:
                images = await self._request_generation(prompt, overrides)
        except Exception as exc:
            logger.error("OpenAI Image 2 接口请求失败", exc_info=True)
            await event.send(event.plain_result(f"生成失败：{exc}"))
            return
        finally:
            self.active_generations.pop(session_key, None)

        elapsed = time.perf_counter() - start
        if not images:
            await event.send(event.plain_result("生成失败：接口没有返回可用图片。"))
            return

        summary = self._format_result_summary(
            mode=mode,
            elapsed=elapsed,
            image_count=len(images),
            overrides=overrides,
            optimization_used=optimization_used,
        )
        chain: list[Any] = [Comp.Plain(summary)]
        if self.conf.get("reply_to_source_message", False):
            chain.insert(0, Comp.Reply(id=event.message_obj.message_id))
        chain.extend(Comp.Image.fromBase64(item["b64"]) for item in images if item.get("b64"))
        await event.send(event.chain_result(chain))

    def _validate_base_config(self) -> str | None:
        if not str(self.conf.get("api_key", "")).strip():
            return "插件未配置 API Key。"
        if not str(self.conf.get("base_url", "")).strip():
            return "插件未配置 Base URL。"
        try:
            self._parse_extra_headers()
        except ValueError as exc:
            return f"额外请求头配置错误：{exc}"
        return None

    async def _request_generation(
        self, prompt: str, overrides: dict[str, Any]
    ) -> list[dict[str, str]]:
        model = str(overrides.get("model") or self.conf.get("model", DEFAULT_MODEL)).strip()
        size = str(overrides.get("size") or self.conf.get("default_size", DEFAULT_SIZE)).strip()
        quality = str(
            overrides.get("quality") or self.conf.get("default_quality", DEFAULT_QUALITY)
        ).strip()
        response_format = str(
            overrides.get("response_format")
            or self.conf.get("response_format", DEFAULT_RESPONSE_FORMAT)
        ).strip()
        background = str(overrides.get("background") or "").strip()
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "n": self._parse_n_value(overrides.get("n")),
        }
        if size:
            payload["size"] = size
        if quality and quality.lower() != "auto":
            payload["quality"] = quality
        if response_format and response_format.lower() != "auto":
            payload["response_format"] = response_format
        if background:
            payload["background"] = background

        logger.info(
            "图片生成请求: model=%s size=%s quality=%s images=0 prompt_chars=%s",
            payload.get("model"),
            payload.get("size", "auto"),
            payload.get("quality", "auto"),
            len(prompt),
        )

        response_json = await self._post_json("/v1/images/generations", payload)
        usage = response_json.get("usage")
        if usage:
            logger.info("图片生成 usage: %s", usage)
        return await self._extract_images_from_response(response_json)

    async def _request_generation_with_reference_images(
        self,
        prompt: str,
        loaded_images: list[LoadedImage],
        overrides: dict[str, Any],
    ) -> list[dict[str, str]]:
        model = str(overrides.get("model") or self.conf.get("model", DEFAULT_MODEL)).strip()
        size = str(overrides.get("size") or self.conf.get("default_size", DEFAULT_SIZE)).strip()
        quality = str(
            overrides.get("quality") or self.conf.get("default_quality", DEFAULT_QUALITY)
        ).strip()
        response_format = str(
            overrides.get("response_format")
            or self.conf.get("response_format", DEFAULT_RESPONSE_FORMAT)
        ).strip()
        background = str(overrides.get("background") or "").strip()
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "image": [base64.b64encode(img.data).decode("utf-8") for img in loaded_images],
            "n": self._parse_n_value(overrides.get("n")),
        }
        if size:
            payload["size"] = size
        if quality and quality.lower() != "auto":
            payload["quality"] = quality
        if response_format and response_format.lower() != "auto":
            payload["response_format"] = response_format
        if background:
            payload["background"] = background
        logger.info(
            "文加图走 generations 兼容路由: model=%s size=%s quality=%s images=%s prompt_chars=%s",
            model,
            payload.get("size", "auto"),
            payload.get("quality", "auto"),
            len(payload["image"]),
            len(prompt),
        )
        response_json = await self._post_json("/v1/images/generations", payload)
        usage = response_json.get("usage")
        if usage:
            logger.info("文加图 generations usage: %s", usage)
        return await self._extract_images_from_response(response_json)

    async def _request_image_edit(
        self,
        prompt: str,
        loaded_images: list[LoadedImage],
        overrides: dict[str, Any],
        use_mask: bool,
    ) -> list[dict[str, str]]:
        model = str(overrides.get("model") or self.conf.get("model", DEFAULT_MODEL)).strip()
        size = str(overrides.get("size") or self.conf.get("default_size", DEFAULT_SIZE)).strip()
        quality = str(
            overrides.get("quality") or self.conf.get("default_quality", DEFAULT_QUALITY)
        ).strip()
        output_format = str(
            overrides.get("response_format")
            or self.conf.get("response_format", DEFAULT_RESPONSE_FORMAT)
        ).strip()
        if output_format == "url" and model != "dall-e-2":
            output_format = "auto"

        original = loaded_images[0]
        extra_references: list[LoadedImage] = []
        mask: LoadedImage | None = None

        if use_mask:
            mask = loaded_images[1]
            extra_references = loaded_images[2:]
        else:
            extra_references = loaded_images[1:]

        attempts = self._build_edit_attempts(
            model=model,
            prompt=prompt,
            size=size,
            quality=quality,
            output_format=output_format,
            n_override=overrides.get("n"),
            original=original,
            extra_references=extra_references,
            mask=mask,
        )
        last_exc: Exception | None = None
        response_json: dict[str, Any] | None = None
        for index, attempt in enumerate(attempts, start=1):
            logger.info(
                "图片编辑请求: attempt=%s/%s model=%s field=%s size=%s quality=%s images=%s mask=%s prompt_chars=%s form_keys=%s",
                index,
                len(attempts),
                model,
                attempt["field_name"],
                attempt["data"].get("size", "auto"),
                attempt["data"].get("quality", "auto"),
                1 + len(extra_references),
                1 if mask is not None else 0,
                len(prompt),
                list(attempt["data"].keys()),
            )
            try:
                response_json = await self._post_multipart(
                    "/v1/images/edits",
                    data=attempt["data"],
                    files=attempt["files"],
                )
                break
            except RuntimeError as exc:
                last_exc = exc
                logger.warning("图片编辑尝试失败: %s", exc)
                if index == len(attempts):
                    raise

        if response_json is None:
            raise last_exc or RuntimeError("图片编辑失败。")
        usage = response_json.get("usage")
        if usage:
            logger.info("图片编辑 usage: %s", usage)
        return await self._extract_images_from_response(response_json)

    def _build_edit_form_data(
        self,
        model: str,
        prompt: str,
        size: str,
        quality: str,
        output_format: str,
        n_override: Any,
        minimal: bool,
    ) -> dict[str, str]:
        data = {
            "prompt": prompt,
            "model": model,
        }
        if minimal:
            return data

        if size and size.lower() != "auto":
            data["size"] = size
        if quality and quality.lower() != "auto":
            data["quality"] = quality
        if output_format and output_format.lower() != "auto":
            data["output_format"] = output_format

        n_value = self._parse_n_value(n_override)
        if n_value > 1:
            data["n"] = str(n_value)
        return data

    def _build_edit_attempts(
        self,
        model: str,
        prompt: str,
        size: str,
        quality: str,
        output_format: str,
        n_override: Any,
        original: LoadedImage,
        extra_references: list[LoadedImage],
        mask: LoadedImage | None,
    ) -> list[dict[str, Any]]:
        prefer_minimal = model == "gpt-image-2"
        attempts: list[dict[str, Any]] = []
        strategy = self._edit_retry_strategy()
        prefer_full_first = self._edit_should_prefer_full_request(
            size=size,
            quality=quality,
            output_format=output_format,
            n_override=n_override,
        )

        variant_specs: list[tuple[str, bool]]
        if strategy == "minimal_only":
            variant_specs = [("image", True), ("image[]", True)]
        elif strategy == "image_only":
            if prefer_minimal:
                variant_specs = [("image", False), ("image", True)] if prefer_full_first else [("image", True), ("image", False)]
            else:
                variant_specs = [("image", False)]
        elif strategy == "image_array_only":
            if prefer_minimal:
                variant_specs = [("image[]", False), ("image[]", True)] if prefer_full_first else [("image[]", True), ("image[]", False)]
            else:
                variant_specs = [("image[]", False)]
        elif prefer_minimal:
            if prefer_full_first:
                variant_specs = [("image", False), ("image[]", False), ("image", True), ("image[]", True)]
            else:
                variant_specs = [("image", True), ("image[]", True), ("image", False), ("image[]", False)]
        else:
            variant_specs = [("image", False), ("image[]", False), ("image", True)]

        for field_name, minimal in variant_specs:
            data = self._build_edit_form_data(
                model=model,
                prompt=prompt,
                size=size,
                quality=quality,
                output_format=output_format,
                n_override=n_override,
                minimal=minimal,
            )
            files = self._build_edit_files(
                field_name=field_name,
                original=original,
                extra_references=extra_references,
                mask=mask,
            )
            attempts.append(
                {
                    "field_name": field_name,
                    "data": data,
                    "files": files,
                }
            )
        return attempts

    def _edit_should_prefer_full_request(
        self,
        size: str,
        quality: str,
        output_format: str,
        n_override: Any,
    ) -> bool:
        if size and size.lower() != "auto":
            return True
        if quality and quality.lower() != "auto":
            return True
        if output_format and output_format.lower() != "auto":
            return True
        try:
            return self._parse_n_value(n_override) > 1
        except ValueError:
            return False

    def _edit_retry_strategy(self) -> str:
        strategy = str(self.conf.get("edit_retry_strategy", "full")).strip()
        if strategy in {"full", "minimal_only", "image_only", "image_array_only"}:
            return strategy
        return "full"

    def _mix_route(self) -> str:
        route = str(self.conf.get("mix_route", "edits")).strip()
        if route in {"edits", "generations"}:
            return route
        return "edits"

    def _build_edit_files(
        self,
        field_name: str,
        original: LoadedImage,
        extra_references: list[LoadedImage],
        mask: LoadedImage | None,
    ) -> list[tuple[str, tuple[str, bytes, str]]]:
        files: list[tuple[str, tuple[str, bytes, str]]] = []
        files.append((field_name, (original.filename, original.data, original.mime_type)))
        for ref in extra_references:
            files.append((field_name, (ref.filename, ref.data, ref.mime_type)))
        if mask is not None:
            files.append(("mask", (mask.filename, mask.data, mask.mime_type)))
        return files

    async def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._post_json_with_options(
            path=path,
            payload=payload,
            headers=self._build_headers(json_request=True),
            timeout=self._timeout_seconds(),
            base_url=self._build_url(path),
            use_absolute_url=True,
        )

    async def _post_json_with_options(
        self,
        path: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
        base_url: str,
        use_absolute_url: bool = False,
    ) -> dict[str, Any]:
        client = self._require_client()
        target_url = base_url if use_absolute_url else self._join_url(base_url, path)
        self._log_json_request_summary(target_url, payload)
        response = await client.post(
            target_url,
            headers=headers,
            json=payload,
            timeout=timeout,
        )
        return await self._decode_response_json(response)

    async def _post_multipart(
        self,
        path: str,
        data: dict[str, str],
        files: list[tuple[str, tuple[str, bytes, str]]],
    ) -> dict[str, Any]:
        client = self._require_client()
        target_url = self._build_url(path)
        self._log_multipart_request_summary(target_url, data, files)
        response = await client.post(
            target_url,
            headers=self._build_headers(json_request=False),
            data=data,
            files=files,
            timeout=self._timeout_seconds(),
        )
        return await self._decode_response_json(response)

    def _log_json_request_summary(self, url: str, payload: dict[str, Any]) -> None:
        logger.info(
            "最终 JSON 请求: url=%s body=%s",
            url,
            json.dumps(
                self._summarize_json_payload_for_log(payload),
                ensure_ascii=False,
                indent=2,
            ),
        )

    def _log_multipart_request_summary(
        self,
        url: str,
        data: dict[str, str],
        files: list[tuple[str, tuple[str, bytes, str]]],
    ) -> None:
        file_summary = [
            {
                "field": field_name,
                "filename": filename,
                "mime_type": mime_type,
                "bytes": len(content),
            }
            for field_name, (filename, content, mime_type) in files
        ]
        logger.info(
            "最终 multipart 请求: url=%s data=%s files=%s",
            url,
            json.dumps(data, ensure_ascii=False, indent=2),
            json.dumps(file_summary, ensure_ascii=False, indent=2),
        )

    def _summarize_json_payload_for_log(self, value: Any, key: str = "") -> Any:
        if isinstance(value, dict):
            return {
                str(child_key): self._summarize_json_payload_for_log(child_value, str(child_key))
                for child_key, child_value in value.items()
            }
        if isinstance(value, list):
            if key == "image":
                return [
                    self._summarize_image_value_for_log(item, index)
                    for index, item in enumerate(value, start=1)
                ]
            return [self._summarize_json_payload_for_log(item, key) for item in value]
        if key == "image":
            return self._summarize_image_value_for_log(value, 1)
        return value

    def _summarize_image_value_for_log(self, value: Any, index: int) -> Any:
        if isinstance(value, str):
            preview = value[:32]
            return {
                "index": index,
                "type": "string",
                "chars": len(value),
                "preview": preview,
            }
        return value

    async def _decode_response_json(self, response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except json.JSONDecodeError:
            text = response.text.strip()
            if response.status_code in {502, 503, 504}:
                raise RuntimeError(
                    f"中转站网关超时或上游处理超时（HTTP {response.status_code}）。"
                    " 这次请求已经实际带图发出，请稍后重试；如果持续出现，建议降低图片尺寸或改用更稳的中转线路。"
                )
            raise RuntimeError(
                f"接口返回了无法解析的内容，状态码 {response.status_code}：{text[:300]}"
            )

        self._log_response_summary(response, payload)

        if response.is_success:
            if isinstance(payload, dict):
                return payload
            raise RuntimeError("接口返回格式异常，未得到 JSON 对象。")

        raise RuntimeError(self._extract_error_message(payload, response.status_code))

    def _extract_error_message(self, payload: Any, status_code: int) -> str:
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                message = error.get("message") or error.get("type") or error.get("code")
                if message:
                    return f"接口错误({status_code})：{message}"
            for key in ("message", "detail", "msg"):
                value = payload.get(key)
                if value:
                    return f"接口错误({status_code})：{value}"
        return f"接口错误({status_code})：请求失败。"

    def _log_response_summary(self, response: httpx.Response, payload: Any) -> None:
        summary: dict[str, Any] = {
            "status_code": response.status_code,
            "content_type": response.headers.get("content-type", ""),
            "url": str(response.request.url),
        }
        if isinstance(payload, dict):
            summary["top_level_keys"] = list(payload.keys())
            for key in ("model", "quality", "size", "background", "output_format", "created"):
                if key in payload:
                    summary[key] = payload.get(key)
            if "usage" in payload:
                summary["usage"] = payload.get("usage")
            data = payload.get("data")
            if isinstance(data, list):
                summary["data_count"] = len(data)
                summary["data_summary"] = [
                    self._summarize_response_item_for_log(item, index)
                    for index, item in enumerate(data, start=1)
                ]
            error = payload.get("error")
            if error is not None:
                summary["error"] = error
        else:
            summary["payload_type"] = type(payload).__name__
        logger.info(
            "接口响应摘要: %s",
            json.dumps(summary, ensure_ascii=False, indent=2),
        )

    def _summarize_response_item_for_log(self, item: Any, index: int) -> Any:
        if isinstance(item, dict):
            summarized: dict[str, Any] = {"index": index, "keys": list(item.keys())}
            if "url" in item:
                summarized["url"] = item.get("url")
            if "revised_prompt" in item:
                summarized["revised_prompt"] = item.get("revised_prompt")
            if "b64_json" in item:
                value = item.get("b64_json")
                if isinstance(value, str):
                    summarized["b64_json_chars"] = len(value)
            return summarized
        if isinstance(item, str):
            return {
                "index": index,
                "type": "string",
                "chars": len(item),
                "preview": item[:120],
            }
        return {
            "index": index,
            "type": type(item).__name__,
        }

    async def _extract_images_from_response(
        self, response_json: dict[str, Any]
    ) -> list[dict[str, str]]:
        items = response_json.get("data")
        if not isinstance(items, list):
            return []

        results: list[dict[str, str]] = []
        for index, item in enumerate(items, start=1):
            if isinstance(item, str):
                if item.startswith("http"):
                    loaded = await self._load_remote_image(item)
                    results.append({"b64": base64.b64encode(loaded.data).decode("utf-8")})
                elif item.startswith("data:"):
                    results.append({"b64": self._strip_data_url_prefix(item)})
                elif item:
                    results.append({"b64": item})
                continue

            if not isinstance(item, dict):
                continue

            b64_value = (
                item.get("b64_json")
                or item.get("base64")
                or item.get("image_base64")
                or item.get("image")
            )
            if isinstance(b64_value, str) and b64_value:
                if b64_value.startswith("data:"):
                    b64_value = self._strip_data_url_prefix(b64_value)
                results.append({"b64": b64_value})
                continue

            url_value = item.get("url") or item.get("image_url")
            if isinstance(url_value, str) and url_value.startswith("http"):
                loaded = await self._load_remote_image(url_value)
                results.append({"b64": base64.b64encode(loaded.data).decode("utf-8")})
                continue

            if "bytes" in item and isinstance(item["bytes"], str):
                results.append({"b64": item["bytes"]})
                continue

            logger.debug(f"跳过无法识别的图片项 #{index}: {item}")
        return results

    async def _load_images(self, sources: list[ImageSource]) -> list[LoadedImage]:
        results: list[LoadedImage] = []
        for source in sources:
            if source.kind == "path":
                results.append(await self._load_local_image(source.value))
            elif source.kind == "file_uri":
                results.append(await self._load_local_image(source.value[8:]))
            elif source.kind == "raw_base64":
                results.append(self._load_base64_image(source.value, source.name))
            else:
                results.append(await self._load_remote_image(source.value))
        return results

    async def _load_local_image(self, path_str: str) -> LoadedImage:
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在：{path}")
        data = await asyncio.to_thread(path.read_bytes)
        self._validate_image_size(len(data), str(path))
        mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
        if not mime_type.startswith(IMAGE_MIME_PREFIX):
            raise ValueError(f"不是支持的图片文件：{path.name}")
        return LoadedImage(data=data, mime_type=mime_type, filename=path.name)

    async def _load_remote_image(self, url: str) -> LoadedImage:
        client = self._require_client()
        response = await client.get(url, timeout=self._timeout_seconds())
        response.raise_for_status()
        data = response.content
        self._validate_image_size(len(data), url)
        mime_type = response.headers.get("content-type", "").split(";", 1)[0].strip()
        if not mime_type.startswith(IMAGE_MIME_PREFIX):
            guess = mimetypes.guess_type(self._name_from_url(url))[0] or ""
            mime_type = guess or "image/png"
        if not mime_type.startswith(IMAGE_MIME_PREFIX):
            raise ValueError(f"远程资源不是图片：{url}")
        return LoadedImage(data=data, mime_type=mime_type, filename=self._name_from_url(url))

    def _load_base64_image(self, raw_value: str, name: str) -> LoadedImage:
        try:
            data = base64.b64decode(raw_value, validate=True)
        except Exception as exc:
            raise ValueError("消息里的 base64 图片无法解析。") from exc
        self._validate_image_size(len(data), name or "base64-image")
        mime_type = mimetypes.guess_type(name or "image.png")[0] or "image/png"
        return LoadedImage(data=data, mime_type=mime_type, filename=name or "image.png")

    def _validate_image_size(self, size_bytes: int, label: str) -> None:
        if size_bytes > MAX_IMAGE_BYTES:
            raise ValueError(f"图片过大，超过 25MB：{label}")

    def _collect_image_sources(self, event: AstrMessageEvent) -> list[ImageSource]:
        images: list[ImageSource] = []
        for comp in event.get_messages():
            self._append_image_source_from_component(comp, images)
            if isinstance(comp, Comp.Reply):
                for nested in getattr(comp, "chain", []) or []:
                    self._append_image_source_from_component(nested, images)
        deduped: list[ImageSource] = []
        seen: set[tuple[str, str]] = set()
        for item in images:
            key = (item.kind, item.value)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped

    def _append_image_source_from_component(
        self, comp: Any, images: list[ImageSource]
    ) -> None:
        url = getattr(comp, "url", None)
        if isinstance(comp, Comp.Image) and isinstance(url, str) and url.startswith("http"):
            images.append(ImageSource(kind="url", value=url, name=self._name_from_url(url)))
            return
        if (
            isinstance(comp, Comp.File)
            and isinstance(url, str)
            and url.startswith("http")
            and self._looks_like_image(url)
        ):
            images.append(ImageSource(kind="url", value=url, name=self._name_from_url(url)))
            return

        file_value = getattr(comp, "file", None)
        if isinstance(file_value, str):
            if isinstance(comp, Comp.Image) and file_value.startswith("http"):
                images.append(
                    ImageSource(kind="url", value=file_value, name=self._name_from_url(file_value))
                )
                return
            if file_value.startswith("http") and self._looks_like_image(file_value):
                images.append(
                    ImageSource(kind="url", value=file_value, name=self._name_from_url(file_value))
                )
                return
            if file_value.startswith("file:///"):
                local_path = file_value[8:]
                mime_type = mimetypes.guess_type(local_path)[0] or ""
                if mime_type.startswith(IMAGE_MIME_PREFIX) or Path(local_path).exists():
                    images.append(
                        ImageSource(
                            kind="file_uri",
                            value=file_value,
                            name=Path(local_path).name,
                        )
                    )
                    return
            if file_value.startswith("base64://"):
                images.append(
                    ImageSource(
                        kind="raw_base64",
                        value=file_value.removeprefix("base64://"),
                        name="message_image.png",
                    )
                )
                return
            if Path(file_value).exists():
                mime_type = mimetypes.guess_type(file_value)[0] or ""
                if mime_type.startswith(IMAGE_MIME_PREFIX):
                    images.append(
                        ImageSource(kind="path", value=file_value, name=Path(file_value).name)
                    )
                    return

    def _looks_like_image(self, url: str) -> bool:
        path = urlparse(url).path.lower()
        mime_guess = mimetypes.guess_type(path)[0] or ""
        if mime_guess.startswith(IMAGE_MIME_PREFIX):
            return True
        return any(path.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"))

    def _name_from_url(self, url: str) -> str:
        path = urlparse(url).path
        name = Path(path).name or "image.png"
        if "." not in name:
            return f"{name}.png"
        return name

    def _build_headers(self, json_request: bool) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {str(self.conf.get('api_key', '')).strip()}",
        }
        if json_request:
            headers["Content-Type"] = "application/json"
        headers.update(self._parse_extra_headers())
        return headers

    def _parse_extra_headers(self) -> dict[str, str]:
        raw = str(self.conf.get("extra_headers", "") or "").strip()
        return self._parse_headers_text(raw)

    def _parse_headers_text(self, raw: str) -> dict[str, str]:
        if not raw:
            return {}

        if raw.startswith("{"):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON 解析失败：{exc.msg}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("JSON 格式必须是对象。")
            return {str(key): str(value) for key, value in parsed.items()}

        headers: dict[str, str] = {}
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            if ":" not in line:
                raise ValueError(f"无效请求头：{line}")
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                raise ValueError(f"无效请求头：{line}")
            headers[key] = value
        return headers

    async def _maybe_optimize_prompt(
        self,
        event: AstrMessageEvent,
        prompt: str,
        mode: Literal["txt2img", "miximg", "img2img", "edit"],
        overrides: dict[str, Any],
    ) -> tuple[str, bool]:
        if not self._should_optimize_prompt(overrides):
            return prompt, False

        config_error = self._validate_llm_config()
        if config_error:
            await event.send(event.plain_result(f"提示词优化已跳过：{config_error}"))
            return prompt, False

        try:
            optimized_prompt = await self._optimize_prompt_via_llm(prompt, mode)
        except Exception as exc:
            logger.warning("提示词优化失败，回退到原始提示词: %s", exc)
            await event.send(event.plain_result(f"提示词优化失败，已使用原始提示词：{exc}"))
            return prompt, False

        original_chars = len(prompt)
        if optimized_prompt and optimized_prompt != prompt:
            optimized_prompt, clipped = self._apply_llm_prompt_length_limit(optimized_prompt)
            optimized_chars = len(optimized_prompt)
            preview_limit = self._llm_prompt_preview_chars()
            preview = self._truncate_text(optimized_prompt, preview_limit)
            logger.info(
                "提示词优化完成: mode=%s original_chars=%s optimized_chars=%s clipped=%s\n优化后提示词全文:\n%s",
                mode,
                original_chars,
                optimized_chars,
                clipped,
                optimized_prompt,
            )
            details = f"提示词已优化（原始 {original_chars} 字，优化后 {optimized_chars} 字"
            if clipped:
                details += "，并已按长度限制截断"
            details += "）"
            if preview != optimized_prompt:
                details += f"：\n{preview}\n完整内容已写入日志。"
            else:
                details += f"：\n{preview}"
            await event.send(event.plain_result(details))
            return optimized_prompt, True
        logger.info(
            "提示词优化未改变内容: mode=%s original_chars=%s",
            mode,
            original_chars,
        )
        return prompt, False

    def _should_optimize_prompt(self, overrides: dict[str, Any]) -> bool:
        if overrides.get("no_optimize"):
            return False
        if overrides.get("optimize"):
            return True
        return bool(self.conf.get("llm_auto_optimize", False))

    def _validate_llm_config(self) -> str | None:
        api_key = self._llm_api_key()
        base_url = self._llm_base_url()
        if not api_key:
            return "LLM 未配置 API Key。"
        if not base_url:
            return "LLM 未配置 Base URL。"
        try:
            self._llm_headers(json_request=True)
        except ValueError as exc:
            return f"LLM 请求头配置错误：{exc}"
        return None

    async def _optimize_prompt_via_llm(
        self,
        prompt: str,
        mode: Literal["txt2img", "miximg", "img2img", "edit"],
    ) -> str:
        system_prompt = str(self.conf.get("llm_system_prompt", "")).strip()
        mode_hint = MODE_LABELS.get(mode, mode)
        user_prompt = (
            f"当前绘图模式：{mode_hint}\n"
            f"用户原始需求：\n{prompt}\n\n"
            "请直接输出优化后的最终绘图提示词。"
        )
        payload = {
            "model": str(self.conf.get("llm_model", "gpt-4.1-mini")).strip(),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        response_json = await self._post_json_with_options(
            path="/v1/chat/completions",
            payload=payload,
            headers=self._llm_headers(json_request=True),
            timeout=self._llm_timeout_seconds(),
            base_url=self._llm_base_url(),
        )
        return self._extract_chat_completion_text(response_json)

    def _extract_chat_completion_text(self, response_json: dict[str, Any]) -> str:
        choices = response_json.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("LLM 没有返回可用结果。")
        first = choices[0]
        if not isinstance(first, dict):
            raise RuntimeError("LLM 返回格式异常。")
        message = first.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("LLM 返回格式异常。")
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            merged = "".join(parts).strip()
            if merged:
                return merged
        raise RuntimeError("LLM 返回内容为空。")

    def _llm_api_key(self) -> str:
        if self.conf.get("llm_use_same_credentials", True):
            return str(self.conf.get("api_key", "")).strip()
        return str(self.conf.get("llm_api_key", "")).strip()

    def _llm_base_url(self) -> str:
        if self.conf.get("llm_use_same_credentials", True):
            return str(self.conf.get("base_url", DEFAULT_BASE_URL)).strip()
        return str(self.conf.get("llm_base_url", DEFAULT_BASE_URL)).strip()

    def _llm_timeout_seconds(self) -> float:
        try:
            return float(self.conf.get("llm_timeout_seconds", 60))
        except (TypeError, ValueError):
            return 60.0

    def _llm_prompt_preview_chars(self) -> int:
        raw_value = self.conf.get("llm_prompt_preview_chars", DEFAULT_LLM_PREVIEW_CHARS)
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            return DEFAULT_LLM_PREVIEW_CHARS
        return max(80, value)

    def _llm_max_prompt_chars(self) -> int:
        raw_value = self.conf.get("llm_max_prompt_chars", 0)
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            return 0
        return max(0, value)

    def _apply_llm_prompt_length_limit(self, prompt: str) -> tuple[str, bool]:
        limit = self._llm_max_prompt_chars()
        if limit <= 0 or len(prompt) <= limit:
            return prompt, False
        truncated = self._truncate_text(prompt, limit)
        logger.warning(
            "优化后提示词过长，已截断: original_chars=%s max_chars=%s",
            len(prompt),
            limit,
        )
        return truncated, True

    def _truncate_text(self, text: str, limit: int) -> str:
        if limit <= 0 or len(text) <= limit:
            return text
        if limit <= 3:
            return text[:limit]
        return text[: limit - 3].rstrip() + "..."

    def _llm_headers(self, json_request: bool) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._llm_api_key()}"}
        if json_request:
            headers["Content-Type"] = "application/json"
        raw_headers = (
            str(self.conf.get("extra_headers", "")).strip()
            if self.conf.get("llm_use_same_credentials", True)
            else str(self.conf.get("llm_extra_headers", "")).strip()
        )
        headers.update(self._parse_headers_text(raw_headers))
        return headers

    def _build_url(self, path: str) -> str:
        base_url = str(self.conf.get("base_url", DEFAULT_BASE_URL)).strip().rstrip("/")
        return self._join_url(base_url, path)

    def _join_url(self, base_url: str, path: str) -> str:
        base_url = base_url.strip().rstrip("/")
        if base_url.endswith("/v1") and path.startswith("/v1/"):
            return f"{base_url}{path[3:]}"
        return f"{base_url}{path}"

    def _require_client(self) -> httpx.AsyncClient:
        return self._ensure_client()

    def _ensure_client(self) -> httpx.AsyncClient:
        if self.client is None or getattr(self.client, "is_closed", False):
            self.client = httpx.AsyncClient(follow_redirects=True)
        return self.client

    def _parse_command_args(self, raw_args: str) -> tuple[str, dict[str, Any]]:
        if not raw_args:
            return "", {}
        try:
            tokens = shlex.split(raw_args, posix=True)
        except ValueError:
            tokens = raw_args.split()

        prompt_parts: list[str] = []
        overrides: dict[str, Any] = {}
        idx = 0
        while idx < len(tokens):
            token = tokens[idx]
            if token in {"--help", "-h"}:
                overrides["help"] = True
                idx += 1
                continue
            if token.startswith("--"):
                bool_key = BOOLEAN_COMMAND_FLAGS.get(token[2:])
                if bool_key is not None:
                    overrides[bool_key] = True
                    idx += 1
                    continue
                key = COMMAND_FLAGS.get(token[2:])
                if key is not None:
                    if idx + 1 >= len(tokens) or tokens[idx + 1].startswith("--"):
                        raise ValueError(f"参数 {token} 缺少值。")
                    overrides[key] = tokens[idx + 1]
                    idx += 2
                    continue
            prompt_parts.append(token)
            idx += 1
        return " ".join(prompt_parts).strip(), overrides

    def _command_help(
        self, trigger: str, mode: Literal["txt2img", "miximg", "img2img", "edit"]
    ) -> str:
        usage = self._command_help_for_mode(mode)
        text_commands = " / ".join(
            self._config_list("text_to_image_commands", DEFAULT_TEXT_COMMANDS)
        )
        mixed_commands = " / ".join(
            self._config_list("mixed_image_commands", DEFAULT_MIXED_COMMANDS)
        )
        image_commands = " / ".join(
            self._config_list("image_to_image_commands", DEFAULT_IMAGE_COMMANDS)
        )
        edit_commands = " / ".join(
            self._config_list("image_edit_commands", DEFAULT_EDIT_COMMANDS)
        )
        mode_commands = " / ".join(
            self._config_list("input_mode_commands", DEFAULT_MODE_COMMANDS)
        )
        size_options = " / ".join(self._supported_size_options())
        return (
            f"{trigger} 用法：{usage}\n"
            f"所有命令：\n"
            f"文生图：{text_commands}\n"
            f"文加图：{mixed_commands}\n"
            f"图生图：{image_commands}\n"
            f"局部编辑：{edit_commands}\n"
            f"输入模式：{mode_commands}\n"
            f"支持参数：--model --size --quality --n --response-format --background --optimize --no-optimize\n"
            f"分辨率设置方法：在命令后追加 --size 宽x高，例如：{trigger} 提示词 --size 2048x2048\n"
            f"可选分辨率：{size_options}"
        )

    def _command_help_for_mode(
        self, mode: Literal["txt2img", "miximg", "img2img", "edit"]
    ) -> str:
        if mode == "txt2img":
            return "/img 提示词 [--size 1024x1024] [--quality high] [--n 1]"
        if mode == "miximg":
            return "/imgmix 提示词，并附带 1 张或多张参考图。"
        if mode == "img2img":
            return "/img2img 提示词，并附带 1 张或多张参考图。"
        return "/imgedit 提示词，并附带原图 + mask；第 3 张及以后为可选参考图。"

    def _extract_mode_hint(
        self, raw_args: str
    ) -> tuple[Literal["txt2img", "miximg", "img2img", "edit"] | None, str]:
        stripped = raw_args.strip()
        if not stripped:
            return None, ""
        first, _, remainder = stripped.partition(" ")
        mode = MODE_ALIASES.get(first)
        if mode is None:
            return None, stripped
        return mode, remainder.strip()

    def _parse_mode_switch(
        self, text: str
    ) -> Literal["txt2img", "miximg", "img2img", "edit"] | None:
        match = re.match(r"^模式\s+(.+?)\s*$", text)
        if not match:
            return None
        target = MODE_ALIASES.get(match.group(1).strip())
        if target in MODE_LABELS:
            return target  # type: ignore[return-value]
        return None

    def _is_likely_image_request(self, text: str, event: AstrMessageEvent) -> bool:
        normalized = text.strip().lower()
        image_sources = self._collect_image_sources(event)
        score = 0

        trigger_terms = [
            "生成",
            "画",
            "绘制",
            "出图",
            "做图",
            "做一张",
            "画一张",
            "来一张",
            "帮我画",
            "帮我做",
            "create",
            "generate",
            "draw",
            "make",
            "image",
            "picture",
            "poster",
            "logo",
            "wallpaper",
            "cover",
            "avatar",
            "icon",
        ]
        subject_terms = [
            "图",
            "图片",
            "海报",
            "封面",
            "壁纸",
            "头像",
            "插画",
            "场景",
            "城市",
            "都市",
            "人物",
            "角色",
            "建筑",
            "风景",
            "banner",
            "写实",
            "赛博",
            "科幻",
            "二次元",
            "卡通",
        ]
        edit_terms = [
            "修改",
            "改成",
            "替换",
            "去掉",
            "删除",
            "加上",
            "添加",
            "局部",
            "重绘",
            "参考图",
            "按这张图",
            "照着",
            "同款",
            "风格",
            "保留",
            "mask",
        ]

        if any(term in normalized for term in trigger_terms):
            score += 2
        if any(term in text for term in subject_terms):
            score += 1
        if image_sources:
            score += 1
        if any(term in text for term in edit_terms):
            score += 1
        if len(text) <= 80 and ("生成" in text or "画" in text or "做" in text):
            score += 1
        return score >= 2

    def _is_non_generation_image_request(self, text: str, event: AstrMessageEvent) -> bool:
        normalized = text.strip().lower()
        has_image_source = bool(self._collect_image_sources(event))
        if not text:
            return False

        generation_terms = (
            "生成",
            "画",
            "绘制",
            "出图",
            "做图",
            "做一张",
            "画一张",
            "来一张",
            "帮我画",
            "帮我做",
            "改成",
            "修改",
            "替换",
            "去掉",
            "删除",
            "加上",
            "添加",
            "局部",
            "重绘",
            "参考图",
            "按这张图",
            "照着",
            "同款",
            "海报",
            "封面",
            "壁纸",
            "头像",
            "插画",
            "create",
            "generate",
            "draw",
            "make",
            "poster",
            "wallpaper",
            "cover",
            "avatar",
            "icon",
        )
        creative_generation_terms = (
            "画",
            "绘制",
            "出图",
            "做图",
            "做一张",
            "画一张",
            "来一张",
            "帮我画",
            "帮我做",
            "改成",
            "修改",
            "替换",
            "去掉",
            "删除",
            "加上",
            "添加",
            "局部",
            "重绘",
            "参考图",
            "按这张图",
            "照着",
            "同款",
            "海报",
            "封面",
            "壁纸",
            "头像",
            "插画",
            "室内图",
            "效果图",
            "draw",
            "poster",
            "wallpaper",
            "cover",
            "avatar",
            "icon",
        )
        analysis_terms = (
            "是否属实",
            "属实",
            "真假",
            "真伪",
            "真的假的",
            "是不是假的",
            "是不是p",
            "是不是 p",
            "p图",
            "ps",
            "伪造",
            "辟谣",
            "谣言",
            "查证",
            "核实",
            "验证",
            "鉴定",
            "识别",
            "判断",
            "分析",
            "看一下",
            "看看",
            "搜一下",
            "搜搜",
            "搜索",
            "查询",
            "查一下",
            "查找",
            "联网",
            "来源",
            "出处",
            "原图",
            "原始图片",
            "图片内容",
            "图里",
            "图中",
            "这张图是什么",
            "是什么图",
            "ai生成",
            "ai 生成",
            "是不是ai",
            "是不是 ai",
            "是ai生成",
            "是 ai 生成",
            "ai画的",
            "ai 画的",
            "ai图",
            "ai 图",
            "机器生成",
            "模型生成",
            "fact check",
            "verify",
            "source",
            "authentic",
            "real or fake",
            "reverse image",
            "search",
        )
        has_generation = any(term in text or term in normalized for term in generation_terms)
        has_analysis = any(term in text or term in normalized for term in analysis_terms)
        has_creative_generation = any(
            term in text or term in normalized for term in creative_generation_terms
        )
        if has_analysis and not has_generation:
            return True
        if has_image_source and has_analysis and any(
            term in text for term in ("是否", "是不是", "真假", "真伪", "属实", "来源", "出处")
        ):
            return True
        if has_image_source and has_analysis and not has_creative_generation:
            return True
        return False

    def _should_passthrough_for_llm_planning(self, text: str) -> bool:
        normalized = text.strip().lower()
        force_direct_terms = (
            "直接画",
            "直接生成",
            "直接出图",
            "不用搜索",
            "不要搜索",
            "不用联网",
            "不要联网",
            "别搜索",
            "别联网",
        )
        if any(term in text for term in force_direct_terms):
            return False

        research_terms = (
            "搜索",
            "搜搜",
            "搜一下",
            "联网",
            "查找",
            "查询",
            "检索",
            "查资料",
            "找资料",
            "找参考",
            "找素材",
            "调研",
            "研究",
            "分析",
            "了解一下",
            "官网",
            "最新",
            "新闻",
            "资料",
            "信息",
            "web search",
            "search",
            "google",
            "browse",
        )
        sequence_terms = (
            "先",
            "然后",
            "再",
            "之后",
            "最后",
            "基于",
            "根据",
            "参考",
            "整理",
        )
        image_terms = (
            "画",
            "生成",
            "出图",
            "做图",
            "图片",
            "海报",
            "封面",
            "室内图",
            "效果图",
            "插画",
            "image",
            "picture",
            "poster",
            "render",
        )

        has_research = any(term in text or term in normalized for term in research_terms)
        has_sequence = any(term in text for term in sequence_terms)
        has_image = any(term in text or term in normalized for term in image_terms)
        return has_research and has_image and (has_sequence or len(text) > 20)

    def _extract_prompt_from_llm_response(self, text: str) -> str:
        if not text:
            return ""
        marker_patterns = [
            r"(?:图片提示词|成图提示词|最终提示词|绘图提示词|提示词)\s*[:：]\s*(.+)",
            r"(?:可以直接用|可用于生成)[：:\s]+(.+)",
        ]
        for pattern in marker_patterns:
            match = re.search(pattern, text, flags=re.S)
            if match:
                return self._clean_llm_prompt_text(match.group(1))
        return self._clean_llm_prompt_text(text)

    def _clean_llm_prompt_text(self, text: str) -> str:
        lines: list[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("```"):
                continue
            if line.startswith(("我先", "等图片工具", "图片生成工具这边", "图没能", "image2 生成失败")):
                continue
            lines.append(line)
        prompt = "\n".join(lines).strip()
        prompt = re.sub(r"^\*{1,2}(.+?)\*{1,2}$", r"\1", prompt, flags=re.M)
        prompt = prompt.replace("**", "")
        return prompt[:6000].strip()

    def _infer_natural_language_mode(
        self, text: str, event: AstrMessageEvent
    ) -> Literal["txt2img", "miximg", "img2img", "edit"]:
        image_sources = self._collect_image_sources(event)
        if len(image_sources) >= 2 and any(
            term in text for term in ("局部", "修改", "替换", "去掉", "添加", "加上", "mask")
        ):
            return "edit"
        if image_sources:
            if any(
                term in text
                for term in ("局部", "修改", "替换", "去掉", "添加", "加上", "mask")
            ):
                return "edit" if len(image_sources) >= 2 else "miximg"
            if any(
                term in text
                for term in ("参考图", "重绘", "按这张图", "照着", "同款", "风格", "保留")
            ):
                return "img2img"
            return "miximg"
        return "txt2img"

    def _normalize_natural_language_prompt(
        self,
        text: str,
        mode: Literal["txt2img", "miximg", "img2img", "edit"],
    ) -> str:
        prompt = text.strip()
        if mode == "txt2img":
            return prompt
        return prompt

    def _format_result_summary(
        self,
        mode: Literal["txt2img", "miximg", "img2img", "edit"],
        elapsed: float,
        image_count: int,
        overrides: dict[str, Any],
        optimization_used: bool = False,
    ) -> str:
        model = str(overrides.get("model") or self.conf.get("model", DEFAULT_MODEL)).strip()
        size = str(overrides.get("size") or self.conf.get("default_size", DEFAULT_SIZE)).strip()
        if not size:
            size = "未指定"
        optimized_line = "提示词优化：已启用\n" if optimization_used else ""
        return (
            f"{MODE_LABELS[mode]}完成\n"
            f"{optimized_line}"
            f"模型：{model}\n"
            f"尺寸：{size}\n"
            f"数量：{image_count}\n"
            f"耗时：{elapsed:.2f}s\n"
        )

    def _parse_n_value(self, value: Any) -> int:
        if value is None or value == "":
            value = self.conf.get("default_n", DEFAULT_N)
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("参数 n 必须是整数。") from exc
        if parsed < 1 or parsed > 10:
            raise ValueError("参数 n 必须在 1-10 之间。")
        return parsed

    def _supported_size_options(self) -> list[str]:
        return [
            "auto",
            "1024x1024",
            "1152x896",
            "896x1152",
            "1344x768",
            "768x1344",
            "1536x1024",
            "1024x1536",
            "2048x2048",
            "2048x1152",
            "1152x2048",
            "3840x2160",
            "2160x3840",
        ]

    def _timeout_seconds(self) -> float:
        try:
            return float(self.conf.get("timeout_seconds", DEFAULT_TIMEOUT))
        except (TypeError, ValueError):
            return DEFAULT_TIMEOUT

    def _max_input_images(self) -> int:
        try:
            value = int(self.conf.get("max_input_images", DEFAULT_MAX_INPUT_IMAGES))
        except (TypeError, ValueError):
            return DEFAULT_MAX_INPUT_IMAGES
        return max(1, value)

    def _config_list(self, key: str, default: list[str]) -> list[str]:
        raw = self.conf.get(key, default)
        if isinstance(raw, list):
            cleaned = [str(item).strip() for item in raw if str(item).strip()]
            return cleaned or default
        if isinstance(raw, str):
            items = [item.strip() for item in raw.split(",") if item.strip()]
            return items or default
        return default

    def _strip_data_url_prefix(self, value: str) -> str:
        if "," not in value:
            return value
        return value.split(",", 1)[1]


class OpenAIImageGenerationTool(FunctionTool):
    def __init__(self, plugin: OpenAIImage2Plugin):
        self.plugin = plugin
        try:
            super().__init__(
                name=self.name,
                parameters=self.parameters,
                description=self.description,
            )
        except TypeError:
            try:
                super().__init__()
            except TypeError:
                pass

    @property
    def name(self) -> str:
        return "openai_image_generation"

    @property
    def description(self) -> str:
        return (
            "当用户明确想生成、绘制、画、做图、出图、P 图、改图、根据参考图重绘或局部编辑图片时调用。"
            "如果用户要求先搜索、联网、查询资料、分析信息或调用其他工具，请先完成这些步骤，"
            "整理出最终绘图提示词后，再调用本工具。"
            "调用本工具时必须用 image2 绘图，不要改用 Python、SVG、画布或其他生图工具。"
            "不要在普通聊天、解释图片内容、翻译、写提示词但未要求出图时调用。"
            "调用后插件会把生成结果直接发送到当前会话。"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": (
                        "用户想要生成或编辑图片的完整提示词。必须保留用户的主体、风格、"
                        "文字内容、尺寸比例、颜色、构图等明确要求。"
                    ),
                },
                "mode": {
                    "type": "string",
                    "enum": ["txt2img", "miximg", "img2img", "edit"],
                    "description": (
                        "绘图模式。无参考图时用 txt2img；基于参考图再创作用 miximg；"
                        "按参考图重绘或风格迁移用 img2img；有原图和 mask 的局部修改用 edit。"
                    ),
                },
                "size": {
                    "type": "string",
                    "description": (
                        "可选图片尺寸，例如 1024x1024、1536x1024、1024x1536、2048x2048。"
                        "用户没有明确要求时留空。"
                    ),
                },
                "quality": {
                    "type": "string",
                    "enum": ["", "auto", "high", "medium", "low"],
                    "description": "可选质量。用户没有明确要求时留空。",
                },
                "n": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "生成图片数量，通常为 1，用户明确要求多张时填写 1-10。",
                },
                "optimize": {
                    "type": "boolean",
                    "description": "用户明确要求优化、润色、增强绘图提示词时设为 true。",
                },
            },
            "required": ["prompt"],
        }

    async def call(
        self,
        context: Any,
        prompt: str,
        mode: str = "txt2img",
        size: str = "",
        quality: str = "",
        n: int = 1,
        optimize: bool = False,
    ) -> str:
        event = self._extract_event(context)
        normalized_mode = self._normalize_mode(mode)
        overrides = self._build_overrides(
            size=size,
            quality=quality,
            n=n,
            optimize=optimize,
        )

        if not prompt.strip():
            return "生成失败：缺少图片提示词。"
        if event is None:
            return "生成失败：无法获取当前消息上下文。"

        try:
            message = await self.plugin.run_llm_tool_generation(
                event=event,
                mode=normalized_mode,
                prompt=prompt.strip(),
                overrides=overrides,
            )
            return message
        except Exception as exc:
            logger.error("OpenAI Image 2 自然语言生图工具执行失败", exc_info=True)
            return f"生成失败：{exc}"

    def _extract_event(self, context: Any) -> AstrMessageEvent | None:
        for attr_name in ("event", "curr_event", "message_event"):
            event = getattr(context, attr_name, None)
            if event is not None and hasattr(event, "send") and hasattr(event, "get_messages"):
                return event
        getter = getattr(context, "get_event", None)
        if callable(getter):
            event = getter()
            if event is not None and hasattr(event, "send") and hasattr(event, "get_messages"):
                return event
        return None

    def _normalize_mode(
        self, mode: str
    ) -> Literal["txt2img", "miximg", "img2img", "edit"]:
        normalized = MODE_ALIASES.get(str(mode).strip())
        if normalized in MODE_LABELS:
            return normalized  # type: ignore[return-value]
        lowered = str(mode).strip().lower()
        if lowered in MODE_LABELS:
            return lowered  # type: ignore[return-value]
        return "txt2img"

    def _build_overrides(
        self,
        size: str,
        quality: str,
        n: int,
        optimize: bool,
    ) -> dict[str, Any]:
        overrides: dict[str, Any] = {}
        if size:
            overrides["size"] = str(size).strip()
        if quality:
            overrides["quality"] = str(quality).strip()
        if n:
            overrides["n"] = n
        if optimize:
            overrides["optimize"] = True
        return overrides
