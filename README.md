# AstrBot OpenAI Image 2
（本项目代码完全由AI生成）

一个面向中转站和 OpenAI 兼容接口的 AstrBot 绘图插件。插件围绕 `gpt-image-1`、`gpt-image-2` 以及中转站兼容图片接口设计，重点解决 AstrBot 群聊/私聊里的自然语言生图、带图重绘、局部编辑和多步信息收集后生图。

## 功能特性

- 文生图
- 文加图
- 图生图
- 局部编辑
- 输入模式
- LLM 提示词优化
- 自然语言触发生图
- 简单生图请求直接路由到 image2，避免被其他工具抢走
- 多步生图请求可先放行给 LLM 搜索/整理，再兜底调用 image2
- 自定义 `base_url`
- 自定义请求头
- 自定义模型名
- 自定义触发词

## 默认命令

- `/img`：文生图
- `/imgmix`：文加图
- `/img2img`：图生图
- `/imgedit`：局部编辑
- `/imgmode`：输入模式

这些触发词都可以在 AstrBot 配置面板里修改。

## 安装

1. 下载本仓库源码或 zip。
2. 将 `astrbot_plugin_openai_image2` 文件夹放入 AstrBot 的 `data/plugins` 目录，或通过 AstrBot WebUI 上传 zip。
3. 在 AstrBot 插件配置页填写 `api_key`、`base_url`、`model` 等配置。
4. 重载或重启 AstrBot。

依赖只有：

```text
httpx>=0.27.0
```

## 自然语言触发

插件同时提供两层自然语言能力：

- 注册 AstrBot LLM 工具 `openai_image_generation`，让模型可以在对话中主动调用 image2。
- 插件自身做简单语义路由，像“生成一个赛博都市”这类请求会直接走 image2，避免模型误用 Python、SVG 或其他图片工具。

相关开关：

- `natural_language_trigger_enabled`：自然语言生图总开关。
- `natural_language_direct_route_enabled`：简单生图请求直接由插件接管并调用 image2，避免被其他工具抢走。
- `natural_language_multistep_passthrough_enabled`：包含“先搜索/联网/查资料/分析，然后再画”等多步意图时，先放行给 LLM 和其他工具处理，最后再调用 `openai_image_generation`。
- `natural_language_multistep_fallback_enabled`：如果 LLM 搜索/整理完成后没有成功调用 `openai_image_generation`，插件会从 LLM 回复中提取最终提示词并兜底调用 image2。

自然语言示例：

```text
帮我画一张赛博朋克猫娘，霓虹灯街景，竖图
用这张参考图做一张奶茶联名海报
把这张图的人物改成戴墨镜
```

例如：

```text
生成一个赛博都市
```

会直接触发 image2。

```text
先联网搜搜豪宅户型，然后再画个豪宅室内图
```

会先放行给 LLM 搜索和整理信息，不会立刻开画。

像下面这类“查真假、查来源、看图识别”的消息，不会被当成生图请求：

```text
@bot 搜一下这张图是否属实
@bot 帮我核实这张图片的来源
@bot 看看这张图是不是 AI 生成的
```

建议在人格/系统提示中补充：

```text
如果用户要求先搜索、联网、查资料或分析信息再画图，请先完成这些步骤，最后必须调用 openai_image_generation 生成图片，不要用 Python 或其他方式自己画。
```

## 配置

- `base_url`：填写你的中转站地址，支持带 `/v1` 或不带 `/v1`
- `api_key`：中转站密钥
- `model`：例如 `gpt-image-1` 或中转站要求的其他模型名
- `extra_headers`：推荐用多行 `Key: Value` 格式

示例：

```text
User-Agent: curl/8.0.1
X-Custom-Header: hello
```

也兼容 JSON：

```json
{
  "User-Agent": "curl/8.0.1",
  "X-Custom-Header": "hello"
}
```

### LLM 提示词优化

插件支持在绘图前先用大语言模型优化提示词，相关配置包括：

- `llm_auto_optimize`
- `llm_use_same_credentials`
- `llm_api_key`
- `llm_base_url`
- `llm_model`
- `llm_extra_headers`
- `llm_timeout_seconds`
- `llm_prompt_preview_chars`
- `llm_max_prompt_chars`
- `llm_system_prompt`

如果 `llm_use_same_credentials=true`，则会复用主绘图接口的 `api_key`、`base_url` 和 `extra_headers`。

启用提示词优化后，插件现在会：

- 在群消息里显示“原始字数 / 优化后字数”的预览
- 将优化后的完整提示词写入 AstrBot 日志
- 可通过 `llm_prompt_preview_chars` 控制群内预览长度
- 可通过 `llm_max_prompt_chars` 限制最终送去绘图的提示词长度

### 中转兼容建议

如果你的中转站对 `gpt-image-2` 带图生成兼容性一般，可以优先尝试：

- `mix_route=edits`
- `edit_retry_strategy=minimal_only`

如果 `edits` 一直超时，也可以临时试验：

- `mix_route=generations`

## 命令示例

### 文生图

```text
/img 赛博朋克猫娘 --size 1024x1024 --quality high --n 1
/img 赛博朋克猫娘 --optimize
```

### 可选分辨率

默认尺寸现在支持 `auto`，也支持下面 12 个常见分辨率：

- `1024x1024`
- `1152x896`
- `896x1152`
- `1344x768`
- `768x1344`
- `1536x1024`
- `1024x1536`
- `2048x2048`
- `2048x1152`
- `1152x2048`
- `3840x2160`
- `2160x3840`

这些分辨率都满足当前 OpenAI 图片尺寸约束，最高给到 `3840x2160`。

### 图生图

发送 `/img2img 一只穿盔甲的柴犬`，并附带 1 张或多张参考图。

### 文加图

发送 `/imgmix 用这个人物挑选一个奶茶品牌做一张联动海报，要求保持图中人物的画风`，并附带 1 张或多张参考图。

### 局部编辑

发送 `/imgedit 给人物戴上墨镜`，并附图：

- 第 1 张：原图
- 第 2 张：mask
- 第 3 张及以后：额外参考图（可选）

mask 透明区域会被作为编辑区域。

## 输入模式

发送：

```text
/imgmode
```

进入输入模式后可以连续发送文本和图片，再发送控制词：

- `开始`：执行当前任务
- `清空`：清空已收集内容
- `取消`：退出输入模式
- `模式 文生图`
- `模式 文加图`
- `模式 图生图`
- `模式 局部编辑`

其中 `模式 文加图` 更偏“给图再补创作要求”，`模式 图生图` 更偏“参考图重绘”；两者底层都使用参考图 + 文本链路，但交互意图区分开了。
如果当前是 `文生图`，后续又追加了图片，插件会自动切换到 `文加图`。

也可以直接指定初始模式：

```text
/imgmode 图生图
/imgmode 文加图
/imgmode 局部编辑
```

## 命令参数

支持的命令行参数：

- `--model`
- `--size`
- `--quality`
- `--n`
- `--response-format`
- `--background`
- `--optimize`
- `--no-optimize`

例如：

```text
/img 一只白猫坐在窗边 --model gpt-image-1 --size 1536x1024 --quality high
```

## 返回内容

插件在成功时会回传：

- 图片
- 耗时
- 模型名
- 尺寸
- 生成数量

默认情况下，结果消息不会引用原消息，以避免 QQ 将参考图显示在回复卡片中；如果你需要保留引用，可以开启 `reply_to_source_message`。

## 接口说明

- 文生图走 `POST /v1/images/generations`
- 文加图和图生图走 `POST /v1/images/edits`
- 局部编辑走 `POST /v1/images/edits`

当 `mix_route=generations` 时，文加图会临时改走 `POST /v1/images/generations` 兼容路由。

## 配置项速览

主要配置项见 `_conf_schema.json`，常用项包括：

- `api_key`
- `base_url`
- `model`
- `extra_headers`
- `timeout_seconds`
- `default_size`
- `default_quality`
- `default_n`
- `mix_route`
- `edit_retry_strategy`
- `response_format`
- `llm_auto_optimize`
- `natural_language_trigger_enabled`
- `natural_language_direct_route_enabled`
- `natural_language_multistep_passthrough_enabled`
- `natural_language_multistep_fallback_enabled`

## 参考与致谢

- [piexian/astrbot_plugin_gemini_image_generation](https://github.com/piexian/astrbot_plugin_gemini_image_generation)：参考其通过 AstrBot LLM 工具实现自然语言生图的思路，并在此基础上增加了直接路由、多步放行和 image2 兜底调用。
- [sukafon/astrbot_plugin_big_banana](https://github.com/sukafon/astrbot_plugin_big_banana)：参考 AstrBot 图片插件的交互和图片处理实践。

## License

MIT
