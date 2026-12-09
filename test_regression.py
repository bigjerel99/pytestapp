import csv
from pathlib import Path

import cv2
import pytest

from coin_counter import COIN_VALUES, count_coins
from diff_finder import find_differences


PROJECT_DIR = Path(__file__).resolve().parent
COIN_IMAGE_DIR = PROJECT_DIR / "sample_images" / "coins"
DIFF_IMAGE_DIR = PROJECT_DIR / "sample_images" / "diff"


def _read_answers(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as answer_file:
        return list(csv.DictReader(answer_file))


@pytest.mark.parametrize(
    "answer",
    _read_answers(COIN_IMAGE_DIR / "answers.csv"),
    ids=lambda answer: answer["file"],
)
def test_coin_counts_match_answer_csv(answer: dict[str, str]) -> None:
    image = cv2.imread(str(COIN_IMAGE_DIR / answer["file"]))
    assert image is not None, f"Could not read {answer['file']}"

    result = count_coins(image)
    expected_counts = {
        denomination: int(answer[f"n_{denomination}"])
        for denomination in COIN_VALUES
    }

    assert result.counts == expected_counts
    assert sum(result.counts.values()) == int(answer["count"])
    assert result.total_won == int(answer["total_won"])


def _parse_boxes(value: str) -> list[tuple[int, int, int, int]]:
    return [
        tuple(map(int, box.split(",")))
        for box in value.split(";")
    ]


@pytest.mark.parametrize(
    "answer",
    _read_answers(DIFF_IMAGE_DIR / "answers.csv"),
    ids=lambda answer: answer["pair"],
)
def test_detected_differences_match_answer_csv(answer: dict[str, str]) -> None:
    image_a = cv2.imread(str(DIFF_IMAGE_DIR / f"{answer['pair']}_a.png"))
    image_b = cv2.imread(str(DIFF_IMAGE_DIR / f"{answer['pair']}_b.png"))
    assert image_a is not None, f"Could not read {answer['pair']}_a.png"
    assert image_b is not None, f"Could not read {answer['pair']}_b.png"

    regions = find_differences(image_a, image_b)
    expected_boxes = _parse_boxes(answer["boxes"])
    assert len(regions) == int(answer["n_diff"])
    assert len(expected_boxes) == int(answer["n_diff"])

    unmatched_indices = set(range(len(regions)))
    for x, y, width, height in expected_boxes:
        center = (x + width // 2, y + height // 2)
        hit_index = next(
            (
                index
                for index in unmatched_indices
                if regions[index].contains(*center)
            ),
            None,
        )
        assert hit_index is not None, f"No detected region contains {center}"
        unmatched_indices.remove(hit_index)

    assert not unmatched_indices
