from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from coin_counter import CoinCountResult, count_coins
from difference_game import render_difference_game


PROJECT_DIR = Path(__file__).resolve().parent
COIN_IMAGE_DIR = PROJECT_DIR / "sample_images" / "coins"
COIN_IMAGES = sorted(COIN_IMAGE_DIR.glob("*.png"))


def _decode_image(image_bytes: bytes) -> np.ndarray | None:
    if not image_bytes:
        return None
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(image_array, cv2.IMREAD_COLOR)


def _annotate_detections(
    image_bgr: np.ndarray,
    result: CoinCountResult,
) -> np.ndarray:
    annotated = image_bgr.copy()
    for detection in result.detections:
        color = (0, 180, 0) if detection.denomination is not None else (0, 0, 255)
        label = (
            str(detection.denomination)
            if detection.denomination is not None
            else "?"
        )
        cv2.circle(
            annotated,
            (detection.x, detection.y),
            detection.radius,
            color,
            3,
        )
        cv2.putText(
            annotated,
            label,
            (detection.x - detection.radius, detection.y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def _render_coin_counter() -> None:
    st.title("한국 동전 합계")
    st.write("사진에서 10원·50원·100원·500원 동전을 찾아 합계를 계산합니다.")
    st.info(
        "예제 사진은 9 px/mm입니다. 실제 사진은 촬영 배율에 따라 다를 수 있으니 "
        "알려진 크기의 동전을 기준으로 배율을 입력하세요. 사진은 저장하거나 외부로 보내지 않습니다."
    )

    pixels_per_mm = st.number_input(
        "이미지 배율 (px/mm)",
        min_value=1.0,
        max_value=100.0,
        value=9.0,
        step=0.5,
        help="예제 사진은 9 px/mm입니다. 실제 사진에서는 기준 동전 지름으로 보정해야 합니다.",
    )
    source = st.radio(
        "사진 가져오기",
        ("예제 사진", "파일 업로드", "카메라 촬영"),
        horizontal=True,
    )

    image_bgr: np.ndarray | None = None
    image_name = ""

    if source == "예제 사진":
        if not COIN_IMAGES:
            st.error("sample_images/coins 폴더에서 예제 PNG 사진을 찾지 못했습니다.")
            return
        image_name = st.selectbox(
            "예제 선택",
            [path.name for path in COIN_IMAGES],
        )
        image_path = COIN_IMAGE_DIR / image_name
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            st.error(f"예제 사진을 읽을 수 없습니다: {image_name}")
            return
    elif source == "파일 업로드":
        uploaded_file = st.file_uploader(
            "동전 사진 선택",
            type=("png", "jpg", "jpeg"),
        )
        if uploaded_file is None:
            st.caption("PNG 또는 JPEG 파일을 선택하면 분석 결과가 표시됩니다.")
            return
        image_name = uploaded_file.name
        image_bgr = _decode_image(uploaded_file.getvalue())
    else:
        camera_file = st.camera_input("동전 사진 촬영")
        if camera_file is None:
            st.caption("카메라로 사진을 촬영하면 분석 결과가 표시됩니다.")
            return
        image_name = "카메라 촬영 사진"
        image_bgr = _decode_image(camera_file.getvalue())

    if image_bgr is None:
        st.error("이미지를 읽을 수 없습니다. 다른 PNG 또는 JPEG 사진을 선택해 주세요.")
        return

    st.caption(image_name)
    result = count_coins(image_bgr, pixels_per_mm=float(pixels_per_mm))
    annotated_rgb = cv2.cvtColor(
        _annotate_detections(image_bgr, result),
        cv2.COLOR_BGR2RGB,
    )
    st.image(annotated_rgb, caption="검출된 동전", width="stretch")

    columns = st.columns(5)
    for column, (denomination, count) in zip(columns, result.counts.items()):
        column.metric(f"{denomination}원", count)
    columns[4].metric("합계", f"{result.total_won:,}원")

    unclassified_count = sum(
        detection.denomination is None for detection in result.detections
    )
    if unclassified_count:
        st.warning(
            f"{unclassified_count}개 동전의 종류를 확정하지 못했습니다. "
            "합계에는 포함되지 않았으니 배율과 사진을 확인해 주세요."
        )
    elif not result.detections:
        st.warning("동전을 찾지 못했습니다. 사진과 이미지 배율을 확인해 주세요.")


def main() -> None:
    st.set_page_config(page_title="한국 동전 합계", page_icon="🪙")
    coin_tab, game_tab = st.tabs(("동전 세기", "틀린 그림 찾기"))
    with coin_tab:
        _render_coin_counter()
    with game_tab:
        render_difference_game()


if __name__ == "__main__":
    main()
