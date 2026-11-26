from aesthetic_finder.pipeline import PUBLIC_DIR, RAW_DIR, REPO_ROOT


def test_raw_data_is_outside_web_root():
    assert not RAW_DIR.is_relative_to(REPO_ROOT / "web")


def test_public_output_is_under_vite_public_directory():
    assert PUBLIC_DIR == REPO_ROOT / "web" / "public" / "data"
