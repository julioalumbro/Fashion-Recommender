import zipfile

from fashion_recommender import images


def test_archive_paths_are_zero_padded_and_foldered():
    assert images.archive_member(108775015) == "images/010/0108775015.jpg"


def test_extract_thumbnails_only_whats_needed_and_skips_absent_photos(tmp_path):
    from PIL import Image

    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (1166, 1750), "navy").save(photo)
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(photo, images.archive_member(108775015))
        zf.write(photo, images.archive_member(706016001))   # in the archive but not requested

    dest = tmp_path / "thumbs"
    assert images.extract([108775015, 999], archive, dest) == (1, 1)   # 999 has no photo
    with Image.open(dest / "108775015.jpg") as thumb:
        assert thumb.width == images.THUMB_WIDTH
    assert not (dest / "706016001.jpg").exists()
    assert images.extract([108775015], archive, dest) == (0, 0)        # already done: skipped
