"""端到端行为测试（HTTP 层）。"""

from __future__ import annotations

import base64

import pytest

from conftest import tone_b64


def _create(client, bid: str = "bc1") -> str:
    r = client.post("/broadcasts", json={"broadcast_id": bid})
    assert r.status_code == 200, r.text
    return r.json()["broadcast_id"]


def _upload(client, bid: str, idx: int, end: bool = False, ms: int = 100):
    r = client.post(
        f"/broadcasts/{bid}/blocks",
        json={
            "block_index": idx,
            "pcm_base64": tone_b64(300 + idx * 50, ms),
            "is_sentence_end": end,
        },
    )
    assert r.status_code == 200, r.text
    return r


def _seal(client, bid: str):
    r = client.post(f"/broadcasts/{bid}/seal", json={})
    assert r.status_code == 200, r.text


def _pull(client, bid: str, req: str):
    return client.post(f"/broadcasts/{bid}/pull", json={"request_id": req})


# ---------- 基础播出与连续序号 ------------------------------------------

def test_plain_playout_contiguous_seq(client):
    bid = _create(client)
    for i in range(4):
        _upload(client, bid, i, end=(i == 3))
    _seal(client, bid)

    seen = []
    for n in range(4):
        r = _pull(client, bid, f"r{n}")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "audio"
        assert body["seq"] == n  # 全局连续，从 0 起
        assert body["kind"] == "main"
        seen.append(body["block_index"])
    assert seen == [0, 1, 2, 3]

    end = _pull(client, bid, "r-end").json()
    assert end["status"] == "ended"
    assert end["last_seq"] == 3


def test_request_id_replay_same_bytes_and_seq(client):
    bid = _create(client)
    _upload(client, bid, 0)
    _upload(client, bid, 1)
    _seal(client, bid)

    first = _pull(client, bid, "same-req").json()
    again = _pull(client, bid, "same-req").json()
    assert first["seq"] == again["seq"] == 0
    assert first["pcm_base64"] == again["pcm_base64"]

    # 进度只推进一次：新请求号拿到的是 seq=1
    nxt = _pull(client, bid, "other-req").json()
    assert nxt["seq"] == 1 and nxt["block_index"] == 1


def test_waiting_does_not_bind_request_or_advance(client):
    bid = _create(client)
    _upload(client, bid, 0)
    # 未封口，块 1 缺失
    a = _pull(client, bid, "w1").json()
    assert a["status"] == "audio" and a["seq"] == 0

    w = _pull(client, bid, "w2").json()
    assert w["status"] == "waiting"
    assert w["last_seq"] == 0

    # 等待期间用过的请求号之后仍可首次领块
    _upload(client, bid, 1)
    late = _pull(client, bid, "w2").json()
    assert late["status"] == "audio" and late["seq"] == 1


# ---------- 更正插播 -----------------------------------------------------

def test_correction_inserted_at_sentence_end_and_resumes(client):
    bid = _create(client)
    for i in range(5):
        _upload(client, bid, i, end=(i in (1, 3)))

    r = client.post(
        f"/broadcasts/{bid}/corrections",
        json={
            "after_index": 1,
            "blocks": [
                {"block_index": 0, "pcm_base64": tone_b64(900, 80)},
                {"block_index": 1, "pcm_base64": tone_b64(950, 80)},
            ],
        },
    )
    assert r.status_code == 200, r.text
    corr_a = r.json()["correction_id"]

    r = client.post(
        f"/broadcasts/{bid}/corrections",
        json={
            "after_index": 3,
            "blocks": [
                {"block_index": 0, "pcm_base64": tone_b64(1200, 120)},
            ],
        },
    )
    assert r.status_code == 200, r.text
    corr_b = r.json()["correction_id"]
    _seal(client, bid)

    schedule = []
    n = 0
    while True:
        body = _pull(client, bid, f"p{n}").json()
        n += 1
        if body["status"] != "audio":
            assert body["status"] == "ended"
            break
        schedule.append(
            (body["seq"], body["kind"], body["block_index"], body["correction_id"])
        )

    kinds = [(k, idx) for _, k, idx, _ in schedule]
    assert kinds == [
        ("main", 0), ("main", 1),
        ("correction", 0), ("correction", 1),
        ("main", 2), ("main", 3),
        ("correction", 0),
        ("main", 4),
    ]
    # 全局播出序号连续
    assert [row[0] for row in schedule] == list(range(8))
    # 更正归属正确
    assert schedule[2][3] == corr_a and schedule[3][3] == corr_a
    assert schedule[6][3] == corr_b


def test_correction_whole_batch_rejected_together(client):
    bid = _create(client)
    _upload(client, bid, 0, end=True)
    bad = base64.b64encode(b"x").decode()  # 奇数字节，非法
    r = client.post(
        f"/broadcasts/{bid}/corrections",
        json={
            "after_index": 0,
            "blocks": [
                {"block_index": 0, "pcm_base64": tone_b64()},
                {"block_index": 1, "pcm_base64": bad},
            ],
        },
    )
    assert r.status_code == 400
    state = client.get(f"/broadcasts/{bid}").json()
    assert state["corrections"] == []  # 整次不受理


def test_correction_rules_conflicts(client):
    bid = _create(client)
    _upload(client, bid, 0, end=True)
    _upload(client, bid, 1, end=False)

    # 锚点不是句末
    r = client.post(
        f"/broadcasts/{bid}/corrections",
        json={"after_index": 1,
              "blocks": [{"block_index": 0, "pcm_base64": tone_b64()}]},
    )
    assert r.status_code == 400

    # 锚点不存在
    r = client.post(
        f"/broadcasts/{bid}/corrections",
        json={"after_index": 9,
              "blocks": [{"block_index": 0, "pcm_base64": tone_b64()}]},
    )
    assert r.status_code == 404

    # 正常挂一条
    r = client.post(
        f"/broadcasts/{bid}/corrections",
        json={"after_index": 0,
              "blocks": [{"block_index": 0, "pcm_base64": tone_b64()}]},
    )
    assert r.status_code == 200

    # 同一句末第二条 → 409
    r = client.post(
        f"/broadcasts/{bid}/corrections",
        json={"after_index": 0,
              "blocks": [{"block_index": 0, "pcm_base64": tone_b64()}]},
    )
    assert r.status_code == 409


def test_late_correction_after_anchor_played_rejected(client):
    bid = _create(client)
    _upload(client, bid, 0, end=True)
    _upload(client, bid, 1, end=True)
    _seal(client, bid)
    _pull(client, bid, "r0")  # seq0：块0 已播出
    r = client.post(
        f"/broadcasts/{bid}/corrections",
        json={"after_index": 0,
              "blocks": [{"block_index": 0, "pcm_base64": tone_b64()}]},
    )
    assert r.status_code == 409


def test_correction_submitted_mid_upload_still_waits_for_block(client):
    bid = _create(client)
    _upload(client, bid, 0, end=True)  # 只有块0，更正锚块0
    r = client.post(
        f"/broadcasts/{bid}/corrections",
        json={"after_index": 0,
              "blocks": [{"block_index": 0, "pcm_base64": tone_b64(880, 90)}]},
    )
    assert r.status_code == 200
    _seal(client, bid)
    sched = []
    for n in range(3):
        body = _pull(client, bid, f"m{n}").json()
        if body["status"] == "audio":
            sched.append((body["kind"], body["block_index"]))
        else:
            assert body["status"] == "ended"
    assert sched == [("main", 0), ("correction", 0)]


# ---------- 撤回 ---------------------------------------------------------

def test_withdraw_before_first_block(client):
    bid = _create(client)
    _upload(client, bid, 0)
    r = client.post(f"/broadcasts/{bid}/withdraw", json={})
    assert r.status_code == 200 and r.json()["withdrawn"] is True

    r = _pull(client, bid, "r")
    assert r.status_code == 410

    # 幂等
    r2 = client.post(f"/broadcasts/{bid}/withdraw", json={})
    assert r2.status_code == 200 and r2.json().get("idempotent") is True


def test_withdraw_after_first_block_rejected(client):
    bid = _create(client)
    _upload(client, bid, 0)
    _seal(client, bid)
    _pull(client, bid, "r0")
    r = client.post(f"/broadcasts/{bid}/withdraw", json={})
    assert r.status_code == 409
    # 播出仍可继续
    assert _pull(client, bid, "r1").json()["status"] == "ended"


def test_waiting_then_withdraw_still_allowed(client):
    bid = _create(client)
    _upload(client, bid, 0)
    assert _pull(client, bid, "r0").json()["status"] == "audio"
    # 已经领过首块 → 不能撤回
    assert client.post(f"/broadcasts/{bid}/withdraw", json={}).status_code == 409

    bid2 = _create(client, "bc2")
    # 一块未领（甚至没上传）即可撤回
    assert client.post(f"/broadcasts/{bid2}/withdraw", json={}).status_code == 200


# ---------- 上传与封口校验 -----------------------------------------------

def test_pcm_validation_rules(client):
    bid = _create(client, "pcm-bc")

    # 空载荷
    r = client.post(
        f"/broadcasts/{bid}/blocks",
        json={"block_index": 0, "pcm_base64": "", "is_sentence_end": False},
    )
    assert r.status_code in (400, 422)

    # 奇数字节
    r = client.post(
        f"/broadcasts/{bid}/blocks",
        json={"block_index": 0, "pcm_base64": base64.b64encode(b"abc").decode(),
              "is_sentence_end": False},
    )
    assert r.status_code == 400

    # 超过 1 秒（32002 字节）
    too_long = base64.b64encode(b"\x00\x00" * 16001).decode()
    r = client.post(
        f"/broadcasts/{bid}/blocks",
        json={"block_index": 0, "pcm_base64": too_long,
              "is_sentence_end": False},
    )
    assert r.status_code == 400

    # 合法边界：恰好 1 秒
    one_sec = base64.b64encode(b"\x00\x00" * 16000).decode()
    r = client.post(
        f"/broadcasts/{bid}/blocks",
        json={"block_index": 0, "pcm_base64": one_sec,
              "is_sentence_end": True},
    )
    assert r.status_code == 200
    assert r.json()["duration_ms"] == 1000


def test_upload_duplicate_and_seal_mismatch(client):
    bid = _create(client, "dup-bc")
    _upload(client, bid, 0)
    r = client.post(
        f"/broadcasts/{bid}/blocks",
        json={"block_index": 0, "pcm_base64": tone_b64(),
              "is_sentence_end": False},
    )
    assert r.status_code == 409

    r = client.post(
        f"/broadcasts/{bid}/seal", json={"expected_blocks": 5}
    )
    assert r.status_code == 409

    assert client.post(f"/broadcasts/{bid}/seal", json={}).status_code == 200
    # 封口后拒绝上传
    r = client.post(
        f"/broadcasts/{bid}/blocks",
        json={"block_index": 1, "pcm_base64": tone_b64(),
              "is_sentence_end": False},
    )
    assert r.status_code == 409


def test_empty_broadcast_cannot_be_sealed(client):
    bid = _create(client, "empty-bc")
    r = client.post(f"/broadcasts/{bid}/seal", json={})
    assert r.status_code == 409
    r = client.post(f"/broadcasts/{bid}/seal", json={"expected_blocks": 0})
    assert r.status_code == 409
    state = client.get(f"/broadcasts/{bid}").json()
    assert state["sealed"] is False
    # 传块后即可正常封口
    _upload(client, bid, 0)
    assert client.post(f"/broadcasts/{bid}/seal", json={}).status_code == 200


def test_missing_block_gap_seal_rejected_but_uploads_kept(client):
    bid = _create(client, "gap-bc")
    _upload(client, bid, 0)
    _upload(client, bid, 2)  # 跳号上传允许，缺块 1

    # 缺块时封口被拒（即使声明块数与实传数量相同）
    r = client.post(f"/broadcasts/{bid}/seal", json={})
    assert r.status_code == 409
    r = client.post(f"/broadcasts/{bid}/seal", json={"expected_blocks": 2})
    assert r.status_code == 409

    # 拒绝后已传内容保留：状态仍未封口，两块仍在
    state = client.get(f"/broadcasts/{bid}").json()
    assert state["sealed"] is False
    assert state["uploaded_main_blocks"] == 2

    # 缺块处只报 waiting，不会越过缺块抢先领块
    assert _pull(client, bid, "r0").json()["seq"] == 0
    w = _pull(client, bid, "r1").json()
    assert w["status"] == "waiting" and w["last_seq"] == 0

    # 仍可补传缺块，补齐后同一请求号首次领到补传块并续播
    _upload(client, bid, 1)
    body = _pull(client, bid, "r1").json()
    assert body["status"] == "audio" and body["seq"] == 1
    assert body["block_index"] == 1
    body = _pull(client, bid, "r2").json()
    assert body["status"] == "audio" and body["seq"] == 2
    assert body["block_index"] == 2
    # 未封口：即使已传块全部领完也只能 waiting
    assert _pull(client, bid, "r3").json()["status"] == "waiting"
    # 块号连续后封口成功，声明块数须与实传相符（实传 3 块）
    r = client.post(f"/broadcasts/{bid}/seal", json={"expected_blocks": 2})
    assert r.status_code == 409
    assert client.post(
        f"/broadcasts/{bid}/seal", json={"expected_blocks": 3}
    ).status_code == 200
    end = _pull(client, bid, "r4").json()
    assert end["status"] == "ended" and end["last_seq"] == 2


def test_pending_correction_waits_for_anchor_sentence_end(client):
    """挂在后面句末上的更正，不能在缺块等待时被抢先领到。"""
    bid = _create(client, "gap-corr")
    _upload(client, bid, 0)
    _upload(client, bid, 2, end=True)  # 缺块 1；块 2 是句末

    r = client.post(
        f"/broadcasts/{bid}/corrections",
        json={
            "after_index": 2,
            "blocks": [{"block_index": 0, "pcm_base64": tone_b64(900, 80)}],
        },
    )
    assert r.status_code == 200

    assert _pull(client, bid, "p0").json()["block_index"] == 0
    # 轮到缺失主块 1：必须等待，更正尚未开始
    w = _pull(client, bid, "p1")
    assert w.json()["status"] == "waiting"

    # 补齐块 1、块 3 后封口：顺序为主0 主1 主2(句末) 更正0 主3
    _upload(client, bid, 1)
    _upload(client, bid, 3)
    _seal(client, bid)
    got = _pull(client, bid, "p1").json()
    assert got["block_index"] == 1 and got["kind"] == "main"
    got = _pull(client, bid, "p2").json()
    assert got["block_index"] == 2 and got["kind"] == "main"
    got = _pull(client, bid, "p3").json()
    assert got["kind"] == "correction" and got["block_index"] == 0
    got = _pull(client, bid, "p4").json()
    assert got["kind"] == "main" and got["block_index"] == 3
    assert _pull(client, bid, "p5").json()["status"] == "ended"


def test_early_correction_remaining_blocks_drained_without_reinsert(client, client_factory):
    """提前开始（旧库迁移）的更正：余块先领完，回到句末不重复插播。"""
    bid = _create(client, "early-corr")
    _upload(client, bid, 0, end=True)
    _upload(client, bid, 1)
    r = client.post(
        f"/broadcasts/{bid}/corrections",
        json={
            "after_index": 0,
            "blocks": [
                {"block_index": 0, "pcm_base64": tone_b64(700, 60)},
                {"block_index": 1, "pcm_base64": tone_b64(750, 60)},
            ],
        },
    )
    cid = r.json()["correction_id"]
    _seal(client, bid)
    # 主块 0（句末）→ 激活更正 → 领走更正块 0
    assert _pull(client, bid, "e0").json()["kind"] == "main"
    first_corr = _pull(client, bid, "e1").json()
    assert first_corr["kind"] == "correction" and first_corr["block_index"] == 0

    state = client.get(f"/broadcasts/{bid}").json()
    assert state["next_phase"] == "correction"

    # 模拟重启：游标停在更正块 1；同请求号重放原字节原序号
    client.__exit__(None, None, None)
    client2 = client_factory()
    replay = client2.post(
        f"/broadcasts/{bid}/pull", json={"request_id": "e1"}
    ).json()
    assert replay["seq"] == first_corr["seq"] == 1
    assert replay["pcm_base64"] == first_corr["pcm_base64"]

    # 余块先领完
    rest = client2.post(
        f"/broadcasts/{bid}/pull", json={"request_id": "e2"}
    ).json()
    assert rest["kind"] == "correction" and rest["block_index"] == 1
    assert rest["correction_id"] == cid
    # 接回主节目：不会在句末处重复插播
    back = client2.post(
        f"/broadcasts/{bid}/pull", json={"request_id": "e3"}
    ).json()
    assert back["kind"] == "main" and back["block_index"] == 1
    assert client2.post(
        f"/broadcasts/{bid}/pull", json={"request_id": "e4"}
    ).json()["status"] == "ended"
    # 更正只播了一次（2 块），主 2 块，共 4 个音频回执
    state = client2.get(f"/broadcasts/{bid}").json()
    assert state["next_seq"] == 4 and state["next_phase"] == "main"


# ---------- 重启持久化 ----------------------------------------------------

def test_restart_replays_same_bytes_and_seq(client_factory):
    # 第一个进程：建播出、上传、挂更正、封口、领首块
    client = client_factory()
    bid = "restart-bc"
    _create(client, bid)
    _upload(client, bid, 0, end=True)
    r = client.post(
        f"/broadcasts/{bid}/corrections",
        json={"after_index": 0,
              "blocks": [{"block_index": 0, "pcm_base64": tone_b64(700, 70)}]},
    )
    assert r.status_code == 200
    _seal(client, bid)

    before = _pull(client, bid, "persist-req").json()
    assert before["status"] == "audio" and before["seq"] == 0

    # 模拟重启：先关旧进程（释放 SQLite 连接），再用同一库文件起新进程
    client.__exit__(None, None, None)
    client2 = client_factory()

    # 重启后游标仍停在"待播更正"阶段
    state0 = client2.get(f"/broadcasts/{bid}").json()
    assert state0["next_phase"] == "correction"
    assert state0["next_seq"] == 1

    replay = client2.post(
        f"/broadcasts/{bid}/pull", json={"request_id": "persist-req"}
    ).json()
    assert replay["status"] == "audio"
    assert replay["seq"] == before["seq"] == 0
    assert replay["pcm_base64"] == before["pcm_base64"]

    nxt = client2.post(
        f"/broadcasts/{bid}/pull", json={"request_id": "after-restart"}
    ).json()
    assert nxt["kind"] == "correction" and nxt["seq"] == 1

    # 更正整条领完后接回主节目
    state = client2.get(f"/broadcasts/{bid}").json()
    assert state["next_phase"] == "main"
    assert state["next_main_index"] == 1
    assert state["next_seq"] == 2


# ---------- 并发：受理先后 -----------------------------------------------

def test_multiple_corrections_ordered_by_anchor_then_submission(client):
    bid = _create(client, "multi-corr")
    for i in range(4):
        _upload(client, bid, i, end=True)

    # 乱序提交：先锚块2，再锚块0，再锚块1
    for anchor in (2, 0, 1):
        r = client.post(
            f"/broadcasts/{bid}/corrections",
            json={"after_index": anchor,
                  "blocks": [{"block_index": 0, "pcm_base64": tone_b64(600 + anchor, 50)}]},
        )
        assert r.status_code == 200
    _seal(client, bid)

    schedule = []
    n = 0
    while True:
        body = _pull(client, bid, f"q{n}").json()
        n += 1
        if body["status"] != "audio":
            assert body["status"] == "ended"
            break
        if body["kind"] == "correction":
            schedule.append(("C", body["correction_id"]))
        else:
            schedule.append(("M", body["block_index"]))

    # 每个主块后跟其更正
    assert [k for k, _ in schedule] == [
        "M", "C", "M", "C", "M", "C", "M"
    ]
    correction_anchors = [
        c["after_index"] for c in client.get(f"/broadcasts/{bid}").json()["corrections"]
    ]
    # 受理顺序保留在事件流水里（2 → 0 → 1）
    assert correction_anchors == [2, 0, 1]


def test_unsealed_never_ends_even_when_all_uploaded_consumed(client):
    bid = _create(client, "unsealed")
    _upload(client, bid, 0)
    assert _pull(client, bid, "u0").json()["status"] == "audio"
    # 没封口：即使已传块全领完，也只能 waiting（可能还有后续块）
    body = _pull(client, bid, "u1").json()
    assert body["status"] == "waiting"
    _seal(client, bid)
    assert _pull(client, bid, "u2").json()["status"] == "ended"


def test_concurrent_pulls_are_serialized_and_complete(client):
    bid = "conc-bc"
    _create(client, bid)
    for i in range(20):
        _upload(client, bid, i, ms=20)
    _seal(client, bid)

    # TestClient 基于 portal，直接用线程池并发打请求
    from concurrent.futures import ThreadPoolExecutor

    def do(req: str):
        return _pull(client, bid, req).json()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(do, [f"c-{i:02d}" for i in range(20)]))

    seqs = sorted(r["seq"] for r in results)
    assert seqs == list(range(20))  # 无重复无跳号
    assert all(r["status"] == "audio" for r in results)


def test_withdraw_races_with_first_pull(client):
    """撤回与领块并发：必有一个先受理，结果只能是两种一致状态之一。"""
    from concurrent.futures import ThreadPoolExecutor
    import threading

    bid = "race-bc"
    _create(client, bid)
    _upload(client, bid, 0)
    _seal(client, bid)

    gate = threading.Event()

    def pull():
        gate.wait()
        return "pull", _pull(client, bid, "race-req").status_code

    def withdraw():
        gate.wait()
        return "withdraw", client.post(
            f"/broadcasts/{bid}/withdraw", json={}
        ).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(pull)
        f2 = pool.submit(withdraw)
        gate.set()
        outcomes = dict([f1.result(), f2.result()])

    pull_code = outcomes["pull"]
    wd_code = outcomes["withdraw"]
    # 情况 A：撤回先受理 → 领块 410，撤回 200
    # 情况 B：领块先受理 → 领块 200，撤回 409
    assert (pull_code, wd_code) in {(410, 200), (200, 409)}
    state = client.get(f"/broadcasts/{bid}").json()
    if wd_code == 200:
        assert state["withdrawn"] is True
    else:
        assert state["withdrawn"] is False


# ---------- 升级迁移：旧库错封场次 ---------------------------------------

def _seed_legacy_db(db_path):
    """用裸 SQLite 造出"旧版本"库：建表后手工塞入旧语义数据。"""
    import sqlite3

    from app.db import SCHEMA
    from conftest import tone_bytes

    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA)
    pcm0 = sqlite3.Binary(tone_bytes(300, 100))
    pcm2 = sqlite3.Binary(tone_bytes(500, 100))

    # 错封场次：只传块 0、2（缺块 1），旧版本按块数封口
    conn.execute(
        "INSERT INTO broadcasts(id, sealed, expected_blocks, withdrawn,"
        " next_phase, next_main_idx, next_corr_row, next_corr_block, next_seq)"
        " VALUES ('legacy-gap', 1, 2, 0, 'main', 1, NULL, 0, 1)"
    )
    conn.execute(
        "INSERT INTO blocks(broadcast_id, block_index, pcm, is_sentence_end, created_seq)"
        " VALUES ('legacy-gap', 0, ?, 0, 1)",
        (pcm0,),
    )
    conn.execute(
        "INSERT INTO blocks(broadcast_id, block_index, pcm, is_sentence_end, created_seq)"
        " VALUES ('legacy-gap', 2, ?, 1, 2)",
        (pcm2,),
    )
    # 旧进程已用请求号 old-req-0 发过块 0，回执落库
    conn.execute(
        "INSERT INTO deliveries(broadcast_id, request_id, seq, pcm, kind,"
        " block_index, is_sentence_end, correction_id)"
        " VALUES ('legacy-gap', 'old-req-0', 0, ?, 'main', 0, 0, NULL)",
        (pcm0,),
    )
    # 挂在块 2（句末）后的更正，旧库里从未开始
    conn.execute(
        "INSERT INTO corrections(broadcast_id, after_index, submitted_seq, state)"
        " VALUES ('legacy-gap', 2, 3, 'pending')"
    )
    conn.execute(
        "INSERT INTO correction_blocks(correction_id, block_index, pcm, is_sentence_end)"
        " VALUES (1, 0, ?, 0)",
        (sqlite3.Binary(tone_bytes(900, 80)),),
    )

    # 对照 1：块号连续的合法封口，迁移不得改动
    conn.execute(
        "INSERT INTO broadcasts(id, sealed, expected_blocks, withdrawn,"
        " next_phase, next_main_idx, next_corr_row, next_corr_block, next_seq)"
        " VALUES ('legacy-ok', 1, 1, 0, 'main', 0, NULL, 0, 0)"
    )
    conn.execute(
        "INSERT INTO blocks(broadcast_id, block_index, pcm, is_sentence_end, created_seq)"
        " VALUES ('legacy-ok', 0, ?, 1, 1)",
        (pcm0,),
    )

    # 对照 2：已撤回的错封场次，迁移不应触碰
    conn.execute(
        "INSERT INTO broadcasts(id, sealed, expected_blocks, withdrawn,"
        " next_phase, next_main_idx, next_corr_row, next_corr_block, next_seq)"
        " VALUES ('legacy-gone', 1, 1, 1, 'main', 0, NULL, 0, 0)"
    )

    # 错封 + 更正已提前开始（active）且还有余块的场次
    conn.execute(
        "INSERT INTO broadcasts(id, sealed, expected_blocks, withdrawn,"
        " next_phase, next_main_idx, next_corr_row, next_corr_block, next_seq)"
        " VALUES ('legacy-active', 1, 2, 0, 'correction', 1, 2, 1, 2)"
    )
    conn.execute(
        "INSERT INTO blocks(broadcast_id, block_index, pcm, is_sentence_end, created_seq)"
        " VALUES ('legacy-active', 0, ?, 1, 1)",
        (pcm0,),
    )
    conn.execute(
        "INSERT INTO blocks(broadcast_id, block_index, pcm, is_sentence_end, created_seq)"
        " VALUES ('legacy-active', 2, ?, 0, 2)",
        (pcm2,),
    )
    conn.execute(
        "INSERT INTO corrections(id, broadcast_id, after_index, submitted_seq, state)"
        " VALUES (2, 'legacy-active', 0, 3, 'active')"
    )
    conn.execute(
        "INSERT INTO correction_blocks(correction_id, block_index, pcm, is_sentence_end)"
        " VALUES (2, 0, ?, 0)",
        (sqlite3.Binary(tone_bytes(700, 60)),),
    )
    conn.execute(
        "INSERT INTO correction_blocks(correction_id, block_index, pcm, is_sentence_end)"
        " VALUES (2, 1, ?, 0)",
        (sqlite3.Binary(tone_bytes(750, 60)),),
    )
    # 旧回执：主块 0（seq0）、更正块 0（seq1）
    conn.execute(
        "INSERT INTO deliveries(broadcast_id, request_id, seq, pcm, kind,"
        " block_index, is_sentence_end, correction_id)"
        " VALUES ('legacy-active', 'a-req-1', 1, ?, 'correction', 0, 0, 2)",
        (sqlite3.Binary(tone_bytes(700, 60)),),
    )
    conn.commit()
    conn.close()


def test_legacy_gap_seal_reopened_and_can_finish_in_place(db_path, client_factory):
    _seed_legacy_db(db_path)
    client = client_factory()  # 打开即执行迁移

    state = client.get("/broadcasts/legacy-gap").json()
    # 错封场次升级后显示为未封口，已传内容保留
    assert state["sealed"] is False
    assert state["uploaded_main_blocks"] == 2
    assert state["next_main_index"] == 1

    # 旧请求号仍返回原字节与原序号
    replay = client.post(
        "/broadcasts/legacy-gap/pull", json={"request_id": "old-req-0"}
    ).json()
    assert replay["status"] == "audio" and replay["seq"] == 0
    assert replay["block_index"] == 0 and replay["kind"] == "main"

    # 缺块处等待，pending 更正不被抢先
    w = client.post(
        "/broadcasts/legacy-gap/pull", json={"request_id": "new-1"}
    ).json()
    assert w["status"] == "waiting" and w["last_seq"] == 0

    # 原场次补齐缺块后再封口，续播：主1 主2 更正0 → ended
    _upload(client, "legacy-gap", 1)
    assert client.post(
        "/broadcasts/legacy-gap/seal", json={}
    ).status_code == 200
    got = client.post(
        "/broadcasts/legacy-gap/pull", json={"request_id": "new-1"}
    ).json()
    assert got["seq"] == 1 and got["block_index"] == 1 and got["kind"] == "main"
    got = client.post(
        "/broadcasts/legacy-gap/pull", json={"request_id": "new-2"}
    ).json()
    assert got["block_index"] == 2 and got["kind"] == "main"
    got = client.post(
        "/broadcasts/legacy-gap/pull", json={"request_id": "new-3"}
    ).json()
    assert got["kind"] == "correction" and got["block_index"] == 0
    end = client.post(
        "/broadcasts/legacy-gap/pull", json={"request_id": "new-4"}
    ).json()
    assert end["status"] == "ended" and end["last_seq"] == 3

    # 迁移留痕
    kinds = [
        e["kind"]
        for e in client.get("/broadcasts/legacy-gap/events?limit=20").json()
    ]
    assert "legacy_seal_reopened" in kinds

    # 对照：合法封口保持，已撤回场次保持撤回
    assert client.get("/broadcasts/legacy-ok").json()["sealed"] is True
    gone = client.get("/broadcasts/legacy-gone").json()
    assert gone["sealed"] is True and gone["withdrawn"] is True


def test_legacy_active_correction_drains_then_resumes_without_reinsert(
    db_path, client_factory
):
    _seed_legacy_db(db_path)
    client = client_factory()

    # 迁移后仍是未封口 + correction 阶段（余块待领）
    state = client.get("/broadcasts/legacy-active").json()
    assert state["sealed"] is False
    assert state["next_phase"] == "correction"

    # 旧请求号重放：原字节、原序号
    replay = client.post(
        "/broadcasts/legacy-active/pull", json={"request_id": "a-req-1"}
    ).json()
    assert replay["seq"] == 1 and replay["kind"] == "correction"

    # 有余块先领完
    rest = client.post(
        "/broadcasts/legacy-active/pull", json={"request_id": "a-req-2"}
    ).json()
    assert rest["seq"] == 2 and rest["kind"] == "correction"
    assert rest["block_index"] == 1 and rest["correction_id"] == 2

    # 回到主节目，缺块 1 等待；不会在句末 0 处重复插播
    w = client.post(
        "/broadcasts/legacy-active/pull", json={"request_id": "a-req-3"}
    ).json()
    assert w["status"] == "waiting" and w["last_seq"] == 2
    state = client.get("/broadcasts/legacy-active").json()
    assert state["next_phase"] == "main" and state["next_main_index"] == 1

    # 补齐并封口，领走最后的主块 2
    _upload(client, "legacy-active", 1)
    assert client.post(
        "/broadcasts/legacy-active/seal", json={}
    ).status_code == 200
    got = client.post(
        "/broadcasts/legacy-active/pull", json={"request_id": "a-req-3"}
    ).json()
    assert got["seq"] == 3 and got["block_index"] == 1
    got = client.post(
        "/broadcasts/legacy-active/pull", json={"request_id": "a-req-4"}
    ).json()
    assert got["seq"] == 4 and got["block_index"] == 2
    assert client.post(
        "/broadcasts/legacy-active/pull", json={"request_id": "a-req-5"}
    ).json()["status"] == "ended"


def test_migration_is_idempotent_across_restarts(db_path, client_factory):
    _seed_legacy_db(db_path)
    first = client_factory()
    assert first.get("/broadcasts/legacy-gap").json()["sealed"] is False
    first.__exit__(None, None, None)
    second = client_factory()  # 再开一次：迁移幂等
    assert second.get("/broadcasts/legacy-gap").json()["sealed"] is False
    reopened = [
        e
        for e in second.get(
            "/broadcasts/legacy-gap/events?limit=50"
        ).json()
        if e["kind"] == "legacy_seal_reopened"
    ]
    assert len(reopened) == 1
