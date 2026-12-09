from __future__ import annotations

from pathlib import Path
import math
import time

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from diff_finder import DifferenceRegion, find_differences


PROJECT_DIR = Path(__file__).resolve().parent
DIFF_IMAGE_DIR = PROJECT_DIR / "sample_images" / "diff"
DIFF_PAIRS = tuple(
    sorted(path.stem[:-2] for path in DIFF_IMAGE_DIR.glob("*_a.png"))
)
GAME_DURATION_SECONDS = 60


def _draw_regions(
    image_rgb: np.ndarray,
    regions: tuple[DifferenceRegion, ...],
    found_indices: set[int],
    reveal_all: bool,
) -> np.ndarray:
    marked = image_rgb.copy()
    for index, region in enumerate(regions):
        if index not in found_indices and not reveal_all:
            continue
        color = (0, 200, 0) if index in found_indices else (255, 0, 0)
        cv2.rectangle(
            marked,
            (region.x, region.y),
            (region.x + region.width - 1, region.y + region.height - 1),
            color,
            3,
        )
    return marked


def _reset_game(pair: str, started: bool) -> None:
    round_number = int(st.session_state.get("diff_round_number", 0)) + 1
    st.session_state["diff_selected_pair"] = pair
    st.session_state["diff_round_number"] = round_number
    st.session_state["diff_found_indices"] = set()
    st.session_state["diff_last_click_time"] = None
    st.session_state["diff_feedback"] = ""
    st.session_state["diff_status"] = "playing" if started else "ready"
    st.session_state["diff_deadline"] = (
        time.monotonic() + GAME_DURATION_SECONDS if started else None
    )


def _apply_click(
    click: object,
    regions: tuple[DifferenceRegion, ...],
    image_width: int,
    image_height: int,
) -> None:
    if not isinstance(click, dict):
        return

    click_time = click.get("unix_time")
    if not isinstance(click_time, int):
        return
    if click_time == st.session_state.get("diff_last_click_time"):
        return
    st.session_state["diff_last_click_time"] = click_time

    deadline = st.session_state.get("diff_deadline")
    if deadline is None or time.monotonic() >= deadline:
        st.session_state["diff_status"] = "timeout"
        return

    x = click.get("x")
    y = click.get("y")
    display_width = click.get("width")
    display_height = click.get("height")
    if not all(
        isinstance(value, (int, float))
        for value in (x, y, display_width, display_height)
    ):
        st.session_state["diff_feedback"] = "클릭 위치를 읽지 못했습니다."
        return
    if display_width <= 0 or display_height <= 0:
        st.session_state["diff_feedback"] = "클릭 위치를 읽지 못했습니다."
        return

    image_x = int(x * image_width / display_width)
    image_y = int(y * image_height / display_height)
    found_indices = set(st.session_state["diff_found_indices"])
    hit_index = next(
        (
            index
            for index, region in enumerate(regions)
            if region.contains(image_x, image_y)
        ),
        None,
    )

    if hit_index is None:
        st.session_state["diff_feedback"] = "다른 곳을 클릭했어요. 다시 찾아보세요."
    elif hit_index in found_indices:
        st.session_state["diff_feedback"] = "이미 찾은 차이예요."
    else:
        found_indices.add(hit_index)
        st.session_state["diff_found_indices"] = found_indices
        st.session_state["diff_feedback"] = (
            f"정답이에요! {len(found_indices)}/{len(regions)}개를 찾았습니다."
        )
        if len(found_indices) == len(regions):
            st.session_state["diff_status"] = "won"


@st.fragment(run_every="1s", key="difference-game-fragment")
def _render_game_fragment(
    pair: str,
    image_a_rgb: np.ndarray,
    image_b_rgb: np.ndarray,
    regions: tuple[DifferenceRegion, ...],
    round_number: int,
) -> None:
    status = st.session_state.get("diff_status", "ready")
    if status == "ready":
        st.info("게임 시작 버튼을 눌러 시작하세요.")
        return

    if status == "playing":
        deadline = st.session_state.get("diff_deadline")
        remaining = (
            0 if deadline is None else math.ceil(deadline - time.monotonic())
        )
        if remaining <= 0:
            status = "timeout"
            st.session_state["diff_status"] = status
        st.metric("남은 시간", f"{max(remaining, 0)}초")

    found_indices = set(st.session_state.get("diff_found_indices", set()))
    reveal_all = status in ("won", "timeout")
    shown_a = _draw_regions(image_a_rgb, regions, found_indices, reveal_all)
    left, right = st.columns(2)
    with left:
        st.caption("A 사진 — 차이가 있는 곳을 클릭하세요")
        click = streamlit_image_coordinates(
            shown_a,
            width="stretch",
            key=f"diff-click-{pair}-{round_number}",
            cursor="crosshair",
        )
    with right:
        st.caption("B 사진 — 비교용")
        st.image(image_b_rgb, width="stretch")

    if status == "playing":
        _apply_click(click, regions, image_a_rgb.shape[1], image_a_rgb.shape[0])

    feedback = st.session_state.get("diff_feedback", "")
    if feedback:
        if st.session_state.get("diff_status") == "won":
            st.success(feedback)
        elif feedback.startswith("정답이에요"):
            st.success(feedback)
        else:
            st.info(feedback)

    if st.session_state.get("diff_status") == "won":
        st.success("모든 차이를 찾았습니다!")
    elif st.session_state.get("diff_status") == "timeout":
        st.warning("시간이 끝났습니다. 찾지 못한 차이를 빨간 상자로 표시했습니다.")


def render_difference_game() -> None:
    st.subheader("틀린 그림 찾기")
    st.write(
        f"{GAME_DURATION_SECONDS}초 안에 A 사진에서 다른 곳을 클릭하세요. "
        "클릭 결과는 바로 알려 드립니다."
    )
    if not DIFF_PAIRS:
        st.error("sample_images/diff 폴더에서 문제 사진을 찾지 못했습니다.")
        return

    pair = st.selectbox("문제 선택", DIFF_PAIRS, key="diff_pair_selector")
    if st.session_state.get("diff_selected_pair") != pair:
        _reset_game(pair, started=False)

    image_a = cv2.imread(str(DIFF_IMAGE_DIR / f"{pair}_a.png"))
    image_b = cv2.imread(str(DIFF_IMAGE_DIR / f"{pair}_b.png"))
    if image_a is None or image_b is None:
        st.error(f"{pair} 사진을 읽을 수 없습니다.")
        return

    regions = find_differences(image_a, image_b)
    if not regions:
        st.error("영상 처리로 차이 위치를 찾지 못했습니다.")
        return

    image_a_rgb = cv2.cvtColor(image_a, cv2.COLOR_BGR2RGB)
    image_b_rgb = cv2.cvtColor(image_b, cv2.COLOR_BGR2RGB)
    if st.session_state.get("diff_status") == "ready":
        left, right = st.columns(2)
        with left:
            st.caption("A 사진")
            st.image(image_a_rgb, width="stretch")
        with right:
            st.caption("B 사진")
            st.image(image_b_rgb, width="stretch")

    button_label = (
        "게임 시작"
        if st.session_state.get("diff_status") == "ready"
        else "다시 시작"
    )
    if st.button(button_label, key=f"diff-start-{pair}"):
        _reset_game(pair, started=True)

    _render_game_fragment(
        pair,
        image_a_rgb,
        image_b_rgb,
        regions,
        int(st.session_state["diff_round_number"]),
    )
