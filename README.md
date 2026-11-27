# JX Clip 处理插件

[JX Clip](https://clip.jinxuan.dev) 的官方处理插件，开源。插件在你自己的 Mac 上运行，把剪藏的视频、播客整理成带时间戳、可搜索的文字稿。

| 插件 | 处理 | 需要 |
|---|---|---|
| `youtube` | YouTube 视频：字幕、章节、热门评论，挑关键帧做 OCR | [`uv`](https://docs.astral.sh/uv/)、`node` |
| `podcast` | 播客（Apple Podcasts、小宇宙、音频链接）：优先用节目方文字稿；没有就在本机语音识别、区分说话人，再用 Claude Code 精修成文字稿和文章 | `uv`、Apple 芯片的 Mac、已登录的 [Claude Code](https://claude.com/claude-code) |

## 安装

在 JX Clip（官网版）里打开 **设置 → 处理插件**，点插件旁边的「安装」。App 会从这个仓库最新的 Release 下载，按 `registry.json` 里的 sha256 校验，然后放进 `~/Library/Application Support/JX Clip/plugins/`。

设置页同一处会检查 `uv` 和 `claude` 是否已安装，缺少时给出可以复制的安装命令。

## 自己改插件

插件就是一个带 `manifest.json` 的文件夹，JX Clip 的核心通过 stdin/stdout 上的 JSON-RPC 和它通信。

1. 把这个仓库 clone 到本地，按需修改。
2. 在 JX Clip 的 **设置 → 处理插件** 里点「添加本地插件文件夹…」，选中修改后的插件文件夹（例如 `youtube/`）。App 用链接而不是复制，你之后的修改会直接生效。
3. 也可以不经过 App，直接测试一个插件：`python3 scripts/drive.py youtube "https://www.youtube.com/watch?v=<id>"`。

模型、要用的 Claude 模型等可以通过环境变量调整，见各插件的源码（`JXPLUGIN_*`）。

## 发布新版本（维护者）

```bash
node scripts/package.mjs dist v2
gh release create v2 dist/* --title v2
```

每个 zip 里是一个插件目录和它依赖的 `_shared/`；改了 `manifest.json` 里的 `version`，App 才会显示「更新」。

## 许可

本仓库代码使用 MIT 许可。插件运行时由 `uv` 在你的电脑上安装的依赖（yt-dlp、PyAV/FFmpeg、MLX、Qwen3-ASR 模型等）各有自己的许可。请只处理你有权保存和使用的内容。
