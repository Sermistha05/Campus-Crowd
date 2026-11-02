"""Unit tests for UI theme, styles, welcome screen, and navigation modules."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import streamlit as st

from app.ui.theme import get_theme_tokens, THEMES
from app.ui.styles import render_html
from app.ui.welcome import load_campus_photos, get_home_blurred_background
from app.ui.components.spiral_component import get_placeholder_station_items
from app.ui.navigation import (
    ALL_PAGES,
    LIVE_OPERATIONS_PAGES,
    ANALYTICS_SYSTEMS_PAGES,
    PAGE_HOME,
    PAGE_FLOW,
    PAGE_MAP,
    PAGE_VISION,
    PAGE_EVAL,
    get_active_page,
    set_active_page,
)


class TestUIModules(unittest.TestCase):
    """Test suite for Control Center UI components."""

    def test_theme_tokens_dark_and_light(self):
        """Ensure both dark and light themes define required styling tokens."""
        for mode in ["dark", "light"]:
            tokens = get_theme_tokens(mode)
            self.assertIn("bg_gradient", tokens)
            self.assertIn("surface_card", tokens)
            self.assertIn("border_color", tokens)
            self.assertIn("text_primary", tokens)
            self.assertIn("accent_light_blue", tokens)
            self.assertIn("glass_blur", tokens)

    def test_empty_photo_directory_handled_gracefully(self):
        """Ensure load_campus_photos returns an empty list without error for empty directory."""
        with TemporaryDirectory() as tmp_dir:
            photos = load_campus_photos(Path(tmp_dir))
            self.assertEqual(photos, [])
            self.assertIsNone(get_home_blurred_background(photos))

    def test_photo_loading_multiple_formats(self):
        """Ensure load_campus_photos reads and encodes JPG, JPEG, PNG, and WebP files."""
        with TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            files = {
                "quad.jpg": b"\xFF\xD8\xFF\xE0" + b"\x00" * 10,
                "library.jpeg": b"\xFF\xD8\xFF\xE0" + b"\x00" * 10,
                "hall.png": b"\x89PNG\r\n\x1a\n" + b"\x00" * 10,
                "tower.webp": b"RIFF" + b"\x00" * 4 + b"WEBP" + b"\x00" * 10,
                "notes.txt": b"text files should be ignored",
            }
            for filename, content in files.items():
                (tmp_path / filename).write_bytes(content)

            photos = load_campus_photos(tmp_path)
            self.assertEqual(len(photos), 4)
            names = {p["filename"] for p in photos}
            self.assertIn("quad.jpg", names)
            self.assertIn("library.jpeg", names)
            self.assertIn("hall.png", names)
            self.assertIn("tower.webp", names)
            self.assertNotIn("notes.txt", names)

            # Check data URI prefixes
            for p in photos:
                self.assertTrue(p["data_uri"].startswith("data:image/"))

    def test_placeholder_station_items_generation(self):
        """Verify placeholder station items are generated for both dark and light themes."""
        for theme in ["dark", "light"]:
            items = get_placeholder_station_items(theme=theme)
            self.assertEqual(len(items), 6)
            for item in items:
                self.assertIn("src", item)
                self.assertIn("label", item)
                self.assertTrue(item["src"].startswith("data:image/svg+xml"))

    def test_navigation_pages_definition(self):
        """Verify all navigation destinations exist and are grouped correctly."""
        self.assertEqual(len(ALL_PAGES), 5)
        self.assertIn(PAGE_HOME, ALL_PAGES)
        self.assertIn(PAGE_FLOW, ALL_PAGES)
        self.assertIn(PAGE_MAP, ALL_PAGES)
        self.assertIn(PAGE_VISION, ALL_PAGES)
        self.assertIn(PAGE_EVAL, ALL_PAGES)

        # Check Live Operations group
        self.assertEqual(len(LIVE_OPERATIONS_PAGES), 3)
        self.assertEqual(LIVE_OPERATIONS_PAGES, [PAGE_HOME, PAGE_FLOW, PAGE_MAP])

        # Check Analytics & Systems group
        self.assertEqual(len(ANALYTICS_SYSTEMS_PAGES), 2)
        self.assertEqual(ANALYTICS_SYSTEMS_PAGES, [PAGE_VISION, PAGE_EVAL])

    def test_navigation_active_page_state(self):
        """Verify active page state retrieval and updating."""
        set_active_page(PAGE_FLOW)
        self.assertEqual(get_active_page(), PAGE_FLOW)
        set_active_page(PAGE_EVAL)
        self.assertEqual(get_active_page(), PAGE_EVAL)
        set_active_page(PAGE_HOME)
        self.assertEqual(get_active_page(), PAGE_HOME)

    def test_menu_component_declaration(self):
        """Verify get_menu_component declares and retrieves component function."""
        from app.ui.navigation import get_menu_component
        comp = get_menu_component()
        self.assertIsNotNone(comp)
        self.assertTrue(callable(comp))


if __name__ == "__main__":
    unittest.main()
