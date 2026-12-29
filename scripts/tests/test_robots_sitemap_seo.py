import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_seo_build import robots_txt_issues, sitemap_index_issues


class RobotsAndSitemapIndexTests(unittest.TestCase):
    def test_valid_robots_txt_passes(self) -> None:
        content = (
            "User-agent: *\n"
            "Allow: /\n"
            "\n"
            "Sitemap: https://agifrontier.github.io/sitemap.xml\n"
        )
        self.assertEqual([], robots_txt_issues(content))

    def test_minimal_robots_txt_without_user_agent_or_allow_fails(self) -> None:
        issues = robots_txt_issues("Sitemap: https://agifrontier.github.io/sitemap.xml\n")
        self.assertEqual(2, len(issues))
        self.assertTrue(any("User-agent: *" in item for item in issues))
        self.assertTrue(any("Allow: /" in item for item in issues))

    def test_valid_sitemap_index_with_lastmod_passes(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap>
    <loc>https://agifrontier.github.io/sitemap-pages.xml</loc>
    <lastmod>2026-12-16</lastmod>
  </sitemap>
  <sitemap>
    <loc>https://agifrontier.github.io/sitemap-tutorials.xml</loc>
    <lastmod>2026-12-28</lastmod>
  </sitemap>
  <sitemap>
    <loc>https://agifrontier.github.io/sitemap-content.xml</loc>
    <lastmod>2026-07-23</lastmod>
  </sitemap>
</sitemapindex>
"""
        self.assertEqual([], sitemap_index_issues(xml))

    def test_sitemap_index_rejects_missing_empty_and_invalid_lastmod(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap>
    <loc>https://agifrontier.github.io/sitemap-pages.xml</loc>
  </sitemap>
  <sitemap>
    <loc>https://agifrontier.github.io/sitemap-tutorials.xml</loc>
    <lastmod></lastmod>
  </sitemap>
  <sitemap>
    <loc>https://agifrontier.github.io/sitemap-content.xml</loc>
    <lastmod>2026-02-30</lastmod>
  </sitemap>
</sitemapindex>
"""
        issues = sitemap_index_issues(xml)
        self.assertEqual(3, len(issues))

    def test_sitemap_index_rejects_malformed_xml(self) -> None:
        issues = sitemap_index_issues("<sitemapindex><sitemap></sitemapindex>")
        self.assertTrue(issues and "invalid sitemap.xml XML" in issues[0])


if __name__ == "__main__":
    unittest.main()
