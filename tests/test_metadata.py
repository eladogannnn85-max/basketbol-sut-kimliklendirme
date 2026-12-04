import pytest

from shot_id.data.metadata import load_metadata


HEADER = (
    "clip_id,player_id,session_id,camera_view,fps,shooting_hand,"
    "shot_id,source,consent_code\n"
)


def _row(
    clip_id="P01_S1_01_0deg",
    player_id="P01",
    session_id="P01_S1",
    camera_view="0deg",
    shooting_hand="R",
    shot_id="shot_01",
    source="own_capture",
    consent_code="CONSENT_P01",
):
    return (
        f"{clip_id},{player_id},{session_id},{camera_view},60,{shooting_hand},"
        f"{shot_id},{source},{consent_code}\n"
    )


def test_metadata_requires_all_protocol_fields(tmp_path):
    path = tmp_path / "metadata.csv"
    path.write_text(
        "clip_id,player_id,session_id,camera_view,fps,source\n"
        "c1,P01,S1,0deg,60,own_capture\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Eksik metadata sütunları"):
        load_metadata(path)


def test_metadata_rejects_missing_hand_shot_or_consent_value(tmp_path):
    path = tmp_path / "metadata.csv"
    path.write_text(HEADER + _row(shooting_hand=""), encoding="utf-8")
    with pytest.raises(ValueError, match="shooting_hand"):
        load_metadata(path)

    path.write_text(HEADER + _row(consent_code=""), encoding="utf-8")
    with pytest.raises(ValueError, match="consent_code"):
        load_metadata(path)

    path.write_text(HEADER + _row(shot_id=""), encoding="utf-8")
    with pytest.raises(ValueError, match="shot_id"):
        load_metadata(path)


def test_metadata_requires_anonymous_player_code(tmp_path):
    path = tmp_path / "metadata.csv"
    path.write_text(HEADER + _row(player_id="Ali Yilmaz"), encoding="utf-8")
    with pytest.raises(ValueError, match="anonim P-kod"):
        load_metadata(path)


def test_shot_id_must_stay_within_one_player_session_but_can_repeat_across_players(tmp_path):
    path = tmp_path / "metadata.csv"
    path.write_text(
        HEADER
        + _row(clip_id="P01_S1_01_0deg", player_id="P01", session_id="P01_S1")
        + _row(clip_id="P01_S1_01_90deg", player_id="P01", session_id="P01_S1", camera_view="90deg")
        + _row(clip_id="P02_S1_01_0deg", player_id="P02", session_id="P02_S1"),
        encoding="utf-8",
    )
    assert len(load_metadata(path)) == 3

    path.write_text(
        HEADER
        + _row(clip_id="P01_S1_01_0deg", player_id="P01", session_id="P01_S1")
        + _row(clip_id="P01_S2_01_0deg", player_id="P01", session_id="P01_S2"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="farklı session_id"):
        load_metadata(path)
