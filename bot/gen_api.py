import socketio
import time
from typing import List, Tuple, Union


class TileType:
    King = 0
    City = 1
    Fog = 2
    Obstacle = 3
    Plain = 4
    Mountain = 5
    Swamp = 6

TilePropTuple = Tuple[int, int, int]


class TileProp:
    def __init__(self, tile_type: int, color_index: Union[int, None], army_size: Union[int, None]):
        self.tile_type = tile_type
        self.color_index = color_index
        self.army_size = army_size


class GBotBase:
    def __init__(self, room_id: str, username: str):
        self.room_id = room_id
        self.username = username
        self.my_player_id = None
        self.color = None
        self.init_game_info = None
        self.game_map = None
        self.turns_count = 0
        self.leader_board_data = None
        self._send_callback = None

    def init_map(self, map_width: int, map_height: int):
        self.game_map = [[TileProp(TileType.Fog, None, None) for _ in range(map_height)] for _ in range(map_width)]

    def patch_map(self, map_diff):
        if not self.game_map:
            return
        map_width = len(self.game_map)
        map_height = len(self.game_map[0])
        flattened = [tile for row in self.game_map for tile in row]
        new_state = [[None for _ in range(map_height)] for _ in range(map_width)]
        i = j = 0
        for diff in map_diff:
            if isinstance(diff, int):
                j += diff
            else:
                flattened[j] = TileProp(*diff)
                j += 1
        for i in range(map_width):
            for j in range(map_height):
                new_state[i][j] = flattened[i * map_height + j]
        self.game_map = new_state

    def handle_move(self):
        pass

    def send_message(self, msg):
        if self._send_callback:
            self._send_callback(msg)
        else:
            print("send_message called but no callback set")


def init_bot(gbot, server_url):
    sio = socketio.Client()

    @sio.event
    def connect():
        print(f"socket client connect to server: {sio.sid}")

    @sio.event
    def update_room(room: dict):
        print("update_room")
        players = room.get("players", [])
        botplayer = next((p for p in players if p.get("id") == gbot.my_player_id), None)
        if botplayer is None:
            # set_player_id 与 update_room 是并发分发的，偶尔 update_room 会先到；
            # 这时不能抛异常，否则会丢掉本次房间状态（包括颜色）。
            return
        # 服务端现在已经保证房主是已连接真人；这里保留兜底，万一旧数据里机器人仍是房主，
        # 就转给第一个在线的真人，但不再依赖它来正确工作。
        if botplayer.get("isRoomHost"):
            humanplayer = next(
                (
                    p
                    for p in players
                    if not p.get("isBot")
                    and not p.get("disconnected")
                    and "bot" not in str(p.get("username", "")).lower()
                ),
                None,
            )
            if humanplayer:
                sio.emit("change_host", humanplayer["id"])
        gbot.color = botplayer.get("color")

    @sio.event
    def set_player_id(player_id: str):
        print(f"set_player_id: {player_id}")
        gbot.my_player_id = player_id

    @sio.event
    def error(title: str, message: str):
        print("GET ERROR FROM SERVER:\n", title, message)

    @sio.event
    def room_message(player: dict, message: str):
        username = player.get("username") if isinstance(player, dict) else "system"
        print(f"room_message: {username} {message}")

    @sio.event
    def game_started(init_game_info: dict):
        print("Game started:", init_game_info)
        # 服务端随 game_started 一并下发颜色，避免 update_room 异步乱序导致 Kongbot
        # 在整个对局里拿到 color=None、永远不移动。
        if init_game_info.get("color") is not None:
            gbot.color = init_game_info["color"]
        gbot.init_game_info = init_game_info
        gbot.init_map(init_game_info["mapWidth"], init_game_info["mapHeight"])

    @sio.event
    def attack_failure(from_p, to, message: str):
        print(f"attack_failure: {from_p} {to} {message}")

    @sio.event
    def game_update(map_diff, turns_count: int, leader_board_data: dict):
        print(f"game_update: {turns_count}")
        gbot.turns_count = turns_count
        gbot.leader_board_data = leader_board_data
        gbot.patch_map(map_diff)

        if sio.connected:
            res = gbot.handle_move()
            if res:
                try:
                    sio.emit("attack", res)
                except Exception as e:
                    print(f"发送 attack 失败: {e}")
        else:
            print("连接已断开，跳过攻击操作")

    @sio.event
    def game_over(captured_by: dict):
        print(f"game_over: {captured_by['username']}")
        print("游戏结束，等待下一局游戏...")
        sio.disconnect()

    @sio.event
    def game_ended(winner: list, replay_link: str):
        if winner and len(winner) > 0:
            print(f"game_ended: {winner[0]['username']} {replay_link}")
        else:
            print(f"game_ended: 游戏被强制结束 {replay_link}")
        print("游戏结束，等待下一局游戏...")
        sio.disconnect()

    sio.connect(server_url + f"?username={gbot.username}&roomId={gbot.room_id}")

    def send_message_callback(msg):
        sio.emit("player_message", msg)

    gbot._send_callback = send_message_callback
    return sio


def start_bot(sio):
    # 机器人不再自动发送 force_start。开局应由真人房主/真人准备触发；
    # 以前这里无条件 force_start 会在没有真人的房间里自动开一局纯机器人游戏。
    sio.wait()


def run_bot(gbot, server_url, wait_time=5, max_games=10, max_lifetime=3600):
    start_time = time.time()
    games_played = 0
    retry_delay = max(wait_time, 5)

    while games_played < max_games and (time.time() - start_time) < max_lifetime:
        sio_obj = None
        try:
            sio_obj = init_bot(gbot, server_url)
            start_bot(sio_obj)
            games_played += 1
            retry_delay = max(wait_time, 5)
            print(f"机器人完成第 {games_played}/{max_games} 局")
        except Exception as e:
            print(f"机器人运行出错: {e}")
            time.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 60)
        finally:
            if sio_obj and sio_obj.connected:
                try:
                    sio_obj.disconnect()
                except Exception:
                    pass

    reason = "达到最大局数" if games_played >= max_games else "超过最大运行时间"
    print(f"机器人退出（{reason}），进程结束")


def leave_room(gbot, server_url):
    try:
        sio = socketio.Client()

        @sio.event
        def connect():
            print(f"连接服务器准备退出房间: {sio.sid}")
            sio.emit("leave_room")
            time.sleep(1)
            sio.disconnect()

        @sio.event
        def disconnect():
            print("已断开连接，退出房间完成")

        sio.connect(server_url + f"?username={gbot.username}&roomId={gbot.room_id}")
        sio.wait()

    except Exception as e:
        print(f"退出房间时出错: {e}")
