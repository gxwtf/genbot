# Guangxue GenBot

配置环境变量

```bash
cp .env.example .env
```

端口号默认为 1214

## 开发环境

```bash
./run_dev.sh
```

## 生产环境

```bash
./run_prod.sh
```

## 接口

1. `GET /type/` 获取所有可用的机器人种类
2. `GET /add/?roomId=2&type=AIgbot`  添加机器人到指定房间
3. `GET /status/` 查看全局机器人状态
4. `GET /status/<room_id>/` 查看指定房间机器人状态
5. `GET /remove/?roomId=2&type=AIgbot` 移除指定房间类型的最后一个机器人
6. `GET /shutdown/` 关闭服务器

## 机器人种类

| 类型 | 说明 | 上限 |
| --- | --- | --- |
| `AIgbot` | 旧版 ResMLP 模型 + 启发式规则（`bot/ai_model.py`，`epoch2.pt`） | 4 |
| `Gbot` | 纯启发式规则 | 8 |
| `Kongbot` | 启发式 + 攻击/防守策略 | 4 |
| `Tbot` | UNet 策略网络（`bot/network.py` + `bot/ai_agent.py`，模型 `bot/models/step=4800-slim.ckpt`）+ 启发式兜底 | 2 |

所有机器人类型总上限 12。`Tbot` 推理默认限制 4 个 torch 线程，可用环境变量 `TBOT_THREADS` 调整；地图超过 24×24 或出现沼泽时自动退回启发式走法。
