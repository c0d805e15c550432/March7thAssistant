"""差分宇宙选卡、局内攻略和秘技开战的离线回归测试。"""

import itertools
from types import SimpleNamespace
from unittest.mock import Mock, call

import cv2
import numpy as np
import pytest

from tasks.weekly import divergent_cards as cards
from tasks.weekly import divergent_universe as task


@pytest.mark.parametrize("text, expected", [
    ("363", 363), ("16.2K", 16200), ("3.6k", 3600), (" １.２ 万", 12000),
    ("1,234", 1234), ("0", 0), ("", None), ("1.2", None), ("1..3K", None), ("推荐1", None),
])
def test_favorite_counts(text, expected):
    assert cards.parse_favorites(text) == expected


def test_only_first_four_guide_rows(monkeypatch):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    for y, count in zip([227, 416, 605, 793, 982], [3, 16, 4, 8, 88]):
        frame[y, 1780] = count
    monkeypatch.setattr(cards, "read_line", lambda region: str(region.max()))
    assert cards.guide_favorites(frame) == [3, 16, 4, 8]


def test_order_and_configurable_fallbacks():
    options = [
        cards.Card(490, "蓝", recommendation=1),
        cards.Card(960, "金", new=True),
        cards.Card(1430, "紫", expanded=True, recommendation=2),
    ]
    assert cards.choose_card(options)[0].x == 960
    assert cards.choose_card(options, prefer_new=False)[1] == "已展开"
    options[1] = cards.Card(960, "金")
    assert cards.choose_card(options, prefer_expanded=False)[0].x == 1430
    options[2] = cards.Card(1430, "紫")
    assert cards.choose_card(options)[0].x == 490
    assert cards.choose_card(options, prefer_recommended=False)[0].x == 960
    options[0] = cards.Card(490, "金")
    assert cards.choose_card(options)[0].x == 490
    assert cards.choose_card(options, prefer_quality=False)[0].x == 960
    options[0] = cards.Card(490)
    assert cards.choose_card(options)[0].x == 960


@pytest.mark.parametrize("kind, centers, colors, expected", [
    ("blessing", [484, 960, 1436], "白白蓝", 1436),
    ("blessing", [484, 960, 1436], "蓝蓝金", 1436),
    ("relic", [484, 960, 1436], "白蓝白", 960),
    ("relic", [960], "金", 960),
    ("wish", [472, 960, 1448], "蓝金紫", 960),
    ("equation", [490, 960, 1430], "紫紫紫", 490),
    ("equation", [490, 960, 1430], "蓝紫金", 1430),
    ("blessing", [722, 1198], "白金", 1198),
    ("relic", [722, 1198], "蓝蓝", 722),
    ("wish", [716, 1204], "蓝紫", 1204),
])
def test_color_bands_and_layout(monkeypatch, kind, centers, colors, expected):
    monkeypatch.setattr(cards, "read_line", lambda _: "")
    hsv = np.zeros((1080, 1920, 3), np.uint8)
    palette = {"白": (120, 10, 151), "蓝": (110, 143, 231), "紫": (128, 143, 253), "金": (17, 116, 218)}
    y = {"wish": 315, "relic": 824}.get(kind, 535)
    for x, color in zip(centers, colors):
        hsv[y - 15:y + 15, x - 190:x + 190] = palette[color]
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    found = cards.detect_cards(frame, kind)
    assert "".join(c.quality for c in found) == colors
    assert cards.choose_card(found)[0].x == expected


def test_book_color_and_corner_are_distinct():
    hsv = np.full((1080, 1920, 3), (125, 115, 128), np.uint8)
    for x, color in [(960, (110, 150, 250)), (1430, (16, 235, 255))]:
        cv2.circle(hsv, (x + 175, 274), 17, (0, 0, 30), -1)
        cv2.rectangle(hsv, (x + 168, 267), (x + 182, 281), color, -1)
    hsv[255:294, 646:685] = (22, 201, 246)
    hsv[255:285, 670:685] = 0
    assert [cards._book_priority(hsv, x) for x in (490, 960, 1430)] == [0, 1, 2]


def test_new_icon_beats_normal_recommendation():
    rgb = np.zeros((1080, 1920, 3), np.uint8)
    for x in (484, 960, 1436):
        rgb[520:560, x - 160:x + 160] = 155
    for x, name in [(640, "rec_blessing"), (1440, "new_blessing")]:
        icon = cards._template(name)
        h, w = icon.shape[:2]
        rgb[270:270 + h, x:x + w] = icon
    found = cards.detect_cards(rgb, "blessing")
    assert found[0].recommendation == 1 and found[2].new
    assert cards.choose_card(found)[0].x == 1436


@pytest.fixture
def game(monkeypatch):
    auto = Mock()
    auto.click_element.return_value = True
    auto.find_element.return_value = True
    clock = SimpleNamespace(sleep=Mock(), monotonic=itertools.count().__next__)
    monkeypatch.setattr(task, "auto", auto)
    monkeypatch.setattr(task, "time", clock)
    monkeypatch.setattr(task, "cfg", SimpleNamespace(
        divergent_guide_enable=True, divergent_technique_enable=True, divergent_technique_delay=2,
        weekly_divergent_stable_mode=False, get_game_hotkey=lambda key, default: default,
    ))
    monkeypatch.setattr(task, "find_interact_prompt", Mock(return_value=False))
    monkeypatch.setattr(task, "get_control_backend", lambda _: "local")
    return task.DivergentUniverse(), auto


def test_guide_runs_once_and_uses_first_team(monkeypatch, game):
    obj, auto = game
    obj._guide_pending = True
    obj._select_card = Mock()
    monkeypatch.setattr(cards, "game_frame", Mock())
    monkeypatch.setattr(cards, "guide_favorites", Mock(return_value=[363, 16200, 3600, 800]))
    auto.find_element.side_effect = [True, True, True, False, False, True, True]
    obj.process_equation()
    obj.process_equation()
    assert obj._select_card.call_count == 2
    entrance, apply, team = auto.click_element.call_args_list
    assert entrance.args[1] == "crop"
    assert apply.args[0] == "快速应用" and round(apply.kwargs["crop"][1] * 1080) == 479
    assert team.args[0] == "使用此队" and round(team.kwargs["crop"][1] * 1080) == 461
    auto.press_key.assert_called_once_with("esc")


def test_guide_does_not_guess_missing_count(monkeypatch, game):
    obj, auto = game
    monkeypatch.setattr(cards, "game_frame", Mock())
    counts = Mock(return_value=[120, None, 500, 1000])
    monkeypatch.setattr(cards, "guide_favorites", counts)
    obj._apply_guide()
    assert counts.call_count == 3
    assert auto.click_element.call_count == 1


def test_unknown_screen_after_guide_receives_no_blind_input(game):
    obj, auto = game
    auto.find_element.return_value = False
    with pytest.raises(RuntimeError, match="返回选择方程"):
        obj._return_to_equation()
    auto.press_key.assert_not_called()
    auto.click_element.assert_not_called()


@pytest.mark.parametrize("new_run,enabled,pending", [(True, True, True), (True, False, False), (False, True, False)])
def test_new_game_and_takeover_have_separate_guide_state(game, monkeypatch, new_run, enabled, pending):
    obj, _ = game
    obj._guide_pending = True
    task.cfg.divergent_guide_enable = enabled
    monkeypatch.setattr(task.time, "monotonic", Mock(side_effect=[0, 7201]))
    assert not obj.loop(new_run=new_run)
    assert obj._guide_pending is pending


@pytest.mark.parametrize("detected,enabled", [(True, True), (False, True), (True, False)])
def test_technique_only_when_enemy_detected(game, detected, enabled):
    obj, auto = game
    task.cfg.divergent_technique_enable = enabled
    obj.check_click_close = Mock(return_value=False)
    obj.check_title = Mock(return_value=False)
    auto.find_element.side_effect = lambda target, *_args, **_kwargs: detected and target.endswith("/enemy.png")
    auto.attach_mock(task.time.sleep, "sleep")
    obj.process_battle_stage()
    events = auto.mock_calls
    assert call.press_mouse() in events
    if detected and enabled:
        key = events.index(call.press_key("e"))
        assert events[key + 1] == call.sleep(2)
        assert key < events.index(call.press_mouse())
    else:
        auto.press_key.assert_not_called()


@pytest.mark.parametrize("instant", [True, False])
def test_blessing_after_technique_or_first_attack_does_not_restart_battle(game, instant):
    obj, auto = game
    task.cfg.get_game_hotkey = lambda key, default: "q" if key == "hotkey_technique" else default
    auto.find_element.side_effect = lambda target, *_args, **_kwargs: (
        target.endswith("/enemy.png") or (not instant and not auto.press_mouse.called)
    )
    obj.check_title = Mock(return_value=True)
    obj.check_click_close = Mock(return_value=False)
    obj.process_battle_stage()
    auto.press_key.assert_called_once_with("q")
    assert auto.press_mouse.call_count == (0 if instant else 1)
    assert obj.process_stage


@pytest.mark.parametrize("custom,expected", [(False, "财富"), (True, "精英")])
def test_elite_is_last_by_default_but_custom_order_wins(game, custom, expected):
    obj, auto = game
    task.cfg.divergent_station_priority_enable = custom
    task.cfg.divergent_station_priority = {"精英": 1, "财富": 2}
    task.cfg.divergent_station_disabled = []
    tags = iter(["精英", "财富", "精英"])

    def recognize(*args, **kwargs):
        auto.matched_text = next(tags)
        return True

    auto.find_element.side_effect = recognize
    obj.process_next_station()
    assert auto.click_element.call_args_list[0].args[0] == expected
