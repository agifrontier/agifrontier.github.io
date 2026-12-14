from __future__ import annotations

import unittest

from scripts.check_built_site import (
    PageParser,
    inline_math_issues_in_block,
    is_user_page,
    likely_kramdown_math_table,
    topic_sitemap_issues,
)


class CheckBuiltSiteTest(unittest.TestCase):
    def test_topic_root_must_remain_in_sitemap(self) -> None:
        path = "topics/ai-agent/index.html"
        self.assertTrue(topic_sitemap_issues(path, 1, ""))
        self.assertEqual([], topic_sitemap_issues(path, 1, "https://agifrontier.github.io/topics/ai-agent/"))

    def test_topic_pagination_must_be_excluded_from_sitemap(self) -> None:
        path = "topics/ai-agent/page/2/index.html"
        self.assertEqual([], topic_sitemap_issues(path, 2, ""))
        self.assertTrue(topic_sitemap_issues(path, 2, "https://agifrontier.github.io/topics/ai-agent/page/2/"))

    def test_curated_guides_are_included_in_full_render_validation(self) -> None:
        self.assertTrue(is_user_page("guides/index.html"))
        self.assertTrue(is_user_page("guides/agent-memory/index.html"))

    def _table(self, html: str) -> tuple[list[str], bool]:
        page = PageParser()
        page.feed(html)
        self.assertEqual(len(page.table_parts), 1)
        return page.table_parts[0], page.table_header_flags[0]

    def test_detects_headerless_table_created_from_math_pipes(self) -> None:
        parts, has_header = self._table(
            "<table><tbody><tr><td>集合大小为 $</td><td>D</td><td>$</td></tr></tbody></table>"
        )

        self.assertTrue(likely_kramdown_math_table(parts, has_header))

    def test_accepts_real_table_with_header(self) -> None:
        parts, has_header = self._table(
            "<table><thead><tr><th>公式</th></tr></thead>"
            "<tbody><tr><td>$O(1)$</td></tr></tbody></table>"
        )

        self.assertFalse(likely_kramdown_math_table(parts, has_header))

    def test_accepts_headerless_layout_table_without_math(self) -> None:
        parts, has_header = self._table(
            "<table><tbody><tr><td>普通文本</td></tr></tbody></table>"
        )

        self.assertFalse(likely_kramdown_math_table(parts, has_header))

    def _math_issues(self, html: str) -> list[str]:
        page = PageParser()
        page.feed(html)
        found: list[str] = []
        for tag, events in page.math_blocks:
            found.extend(inline_math_issues_in_block(tag, events))
        return found

    def test_detects_inline_math_broken_by_em_tag(self) -> None:
        issues = self._math_issues(
            r"<p>三维位置 $\mathbf{p}<em>{\mathrm{L}}, \mathbf{p}</em>{\mathrm{R}} \in \mathbb{R}^3$。</p>"
        )
        self.assertTrue(any("inline math broken by <em>" in item for item in issues))

    def test_detects_inline_math_crossing_strong_tag(self) -> None:
        issues = self._math_issues(
            r"<p><em>*闭环调整损失 $\mathcal{L}_c$**：输出动作 $a_{t+1}^</em>$。</p>"
        )
        self.assertTrue(any("crosses <em>" in item for item in issues))

    def test_detects_triple_dollar_and_unbalanced_bare_dollar(self) -> None:
        triple = self._math_issues(r"<p>使用 \($\gamma\)$ 调节权重。</p>")
        self.assertTrue(any("triple-dollar" in item for item in triple))

        unbalanced = self._math_issues(r"<table><tbody><tr><td>E5 mistral-7b$</td></tr></tbody></table>")
        self.assertTrue(any("unbalanced bare $" in item for item in unbalanced))

    def test_accepts_valid_kramdown_mathjax_and_currency_and_code(self) -> None:
        clean_html = (
            r"<p>三维位置 \(\mathbf{p}_{\mathrm{L}}, \mathbf{p}_{\mathrm{R}} \in \mathbb{R}^3\)、"
            r"成本 $5.576M（假设 $2/h，单任务成本 $0.026 至 $2.75，共省 <strong>$34,900</strong>，预算 m$）。"
            r"命令 <code>echo $HOME &amp;&amp; $USER</code>。</p>"
        )
        self.assertEqual([], self._math_issues(clean_html))


if __name__ == "__main__":
    unittest.main()
