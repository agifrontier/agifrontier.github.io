require 'minitest/autorun'
require 'ostruct'
require 'jekyll'
require_relative '../../_plugins/tutorial-presentation'
require_relative '../../_plugins/article-image-filter'
require_relative '../../_plugins/stable-lastmod'

class TutorialPresentationTest < Minitest::Test
  def test_title_experiment_freezes_navigation_but_not_sitemap_lastmod
    current = Time.iso8601('2026-09-23T16:58:47+08:00')
    previous = '2026-09-04T12:00:00+08:00'
    item = OpenStruct.new(relative_path: '_tutorials/test.md', data: { 'seo_lastmod' => current })
    site = OpenStruct.new(data: { 'seo_title_navigation_baseline' => { '_tutorials/test.md' => previous } })
    result = Jekyll::StableLastmodGenerator.new.send(:navigation_lastmod, item, site, current)
    assert_equal Time.iso8601(previous), result
    assert_equal current, item.data['seo_lastmod']
  end

  def test_non_experiment_navigation_keeps_normal_lastmod
    current = Time.iso8601('2026-09-23T16:58:47+08:00')
    item = OpenStruct.new(relative_path: '_tutorials/other.md')
    site = OpenStruct.new(data: {})
    assert_equal current, Jekyll::StableLastmodGenerator.new.send(:navigation_lastmod, item, site, current)
  end

  def test_invalid_navigation_baseline_fails_instead_of_silently_reordering
    item = OpenStruct.new(relative_path: '_tutorials/test.md')
    site = OpenStruct.new(data: { 'seo_title_navigation_baseline' => { '_tutorials/test.md' => 'invalid-date' } })
    assert_raises(Jekyll::Errors::FatalException) do
      Jekyll::StableLastmodGenerator.new.send(:navigation_lastmod, item, site, Time.now)
    end
  end

  def test_navigation_template_uses_frozen_date
    template = File.read(File.expand_path('../../_includes/tutorial-navigation.liquid', __dir__))
    assert_includes template, "sort: 'navigation_lastmod'"
    refute_includes template, 'seo_lastmod'
  end

  def prepare(data = {}, content = '', facts = {})
    document = OpenStruct.new(data: data, content: content, basename_without_ext: 'sample', url: '/tutorials/sample/')
    site = OpenStruct.new(collections: { 'tutorials' => OpenStruct.new(docs: [document]) },
                          data: { 'paper_metadata' => facts },
                          config: { 'tutorial_topics' => [{ 'name' => 'AI Agent', 'slug' => 'ai-agent' }] })
    Jekyll::TutorialPresentationGenerator.new.generate(site)
    document.data
  end

  def test_legacy_source_keeps_version_and_verified_date
    data = prepare({}, '> ArXiv URL：https://arxiv.org/abs/2608.11095v1',
                   '2608.11095' => { 'published' => '2026-08-12' })
    assert_equal 'https://arxiv.org/abs/2608.11095v1', data['paper_url']
    assert_equal '2026-08-12', data['paper_published']
  end

  def test_missing_paper_date_is_not_guessed
    data = prepare({ 'arxiv_id' => '2608.11095', 'published_at' => '2026-09-04' })
    assert_nil data['paper_published']
    assert_equal 'https://arxiv.org/abs/2608.11095', data['paper_url']
  end

  def test_non_arxiv_source_is_not_labeled_as_paper
    data = prepare({ 'source_url' => 'https://www.anthropic.com/engineering/context', 'paper_published' => '2025-09-29' })
    assert_equal 'https://www.anthropic.com/engineering/context', data['paper_url']
    assert data['source_is_article']
    assert_equal '2025-09-29', data['paper_published']
  end

  def test_openreview_paper_uses_its_real_source_and_date
    data = prepare({ 'arxiv_id' => 'openreview:3hXEPbG0dh' }, '',
                   'openreview:3hXEPbG0dh' => { 'published' => '2026-08-15' })
    assert_equal 'https://openreview.net/forum?id=3hXEPbG0dh', data['paper_url']
    assert_equal '2026-08-15', data['paper_published']
    refute data['source_is_article']
  end

  def test_rejects_untrusted_source_url
    assert_raises(Jekyll::Errors::FatalException) do
      prepare({ 'arxiv_id' => '2608.11095', 'paper_url' => 'javascript:alert(1)' })
    end
  end

  def test_source_must_match_declared_paper
    assert_raises(Jekyll::Errors::FatalException) do
      prepare({ 'arxiv_id' => '2608.11095', 'paper_url' => 'https://arxiv.org/abs/2608.00001' })
    end
  end

  def test_preserves_chinese_title_and_recovers_legacy_heading
    assert_equal '中文标题保持不变', prepare({ 'title' => '中文标题保持不变' }, '## 其他标题')['display_title']
    assert_equal '关于智能体记忆的系统综述', prepare({ 'title' => 'Memory Survey' }, '## 关于智能体记忆的系统综述')['display_title']
    assert_equal 'Memory Survey', prepare({ 'title' => 'Memory Survey' }, '## 引言')['display_title']
  end

  def test_detects_article_math
    assert prepare({}, '公式 $x + y$')['article_has_math']
    refute prepare({}, '纯文字文章')['article_has_math']
  end

  def test_information_bar_after_subtitle_and_idempotent
    renderer = Object.new.extend(Jekyll::TutorialPresentationFilter)
    html = '<h1>标题</h1><p class="paper-original-title">Original title</p><p>正文</p>'
    bar = '<div class="paper-information"><a href="https://arxiv.org/abs/2608.11095">论文原文</a></div>'
    result = renderer.with_paper_information(html, bar)
    fragment = Nokogiri::HTML::DocumentFragment.parse(result)
    assert_equal %w[h1 p div p], fragment.children.select(&:element?).map(&:name)
    assert_equal 1, Nokogiri::HTML::DocumentFragment.parse(renderer.with_paper_information(result, bar)).css('.paper-information').length
  end

  def test_later_images_lazy_with_zoom_and_dimensions
    renderer = Object.new.extend(Jekyll::ArticleImageFilter)
    metadata = { '/images/a.webp' => { 'width' => 1600, 'height' => 800 },
                 '/images/b.webp' => { 'width' => 1000, 'height' => 500 } }
    result = renderer.optimize_article_images('<img src="/images/a.webp"><img src="/images/b.webp">', metadata, '标题')
    images = Nokogiri::HTML::DocumentFragment.parse(result).css('img')
    assert_equal 'eager', images[0]['loading']
    assert_equal 'lazy', images[1]['loading']
    assert_equal '1600', images[0]['width']
    assert_equal '', images[1]['data-zoomable']
  end

  def test_promo_tldr_inserts_after_tldr_paragraph_and_falls_back_idempotently
    renderer = Object.new.extend(Jekyll::TutorialPresentationFilter)
    promo = '<p class="kb-promo-tldr"><a href="/go/kb/">查看完整知识库</a></p>'

    with_tldr = '<h1>标题</h1><div class="paper-information"></div><h2>TL;DR</h2><p>核心结论。</p><h2>方法</h2>'
    res1 = renderer.with_promo_tldr(with_tldr, promo)
    frag1 = Nokogiri::HTML::DocumentFragment.parse(res1)
    assert_equal %w[h1 div h2 p p h2], frag1.children.select(&:element?).map(&:name)
    assert_equal 1, Nokogiri::HTML::DocumentFragment.parse(renderer.with_promo_tldr(res1, promo)).css('.kb-promo-tldr').length

    without_tldr = '<h1>标题</h1><div class="paper-information"></div><p>正文导语。</p>'
    res2 = renderer.with_promo_tldr(without_tldr, promo)
    frag2 = Nokogiri::HTML::DocumentFragment.parse(res2)
    assert_equal %w[h1 div p p], frag2.children.select(&:element?).map(&:name)
    assert_equal 'kb-promo-tldr', frag2.children.select(&:element?)[2]['class']
  end

  def test_heading_anchors_and_toc_extraction
    renderer = Object.new.extend(Jekyll::TutorialPresentationFilter)
    html = '<h1>标题</h1><h2 id="intro">引言</h2><h3>背景</h3><h2>引言</h2>'
    anchored = renderer.ensure_heading_anchors(html)
    items = renderer.extract_tutorial_toc(anchored)
    assert_equal 3, items.length
    assert_equal 'intro', items[0]['id']
    assert_equal 2, items[0]['level']
    assert_equal 3, items[1]['level']
    assert_equal 3, items.map { |i| i['id'] }.uniq.length
  end

  def test_expands_related_tutorials_to_eight_and_sidebar_to_five
    docs = (1..12).map do |i|
      OpenStruct.new(
        basename_without_ext: "art-#{i}",
        url: "/tutorials/art-#{i}/",
        content: '',
        data: {
          'title' => "文章 #{i}",
          'topics' => ['AI Agent'],
          'tags' => i <= 6 ? ['search'] : ['memory'],
          'published_at' => format('2026-12-%02dT10:00:00+08:00', i),
          'related_tutorials' => i == 1 ? %w[art-2 art-3] : []
        }
      )
    end
    site = OpenStruct.new(
      collections: { 'tutorials' => OpenStruct.new(docs: docs) },
      data: { 'paper_metadata' => {} },
      config: { 'tutorial_topics' => [{ 'name' => 'AI Agent', 'slug' => 'ai-agent' }] }
    )
    Jekyll::TutorialPresentationGenerator.new.generate(site)
    first = docs[0].data
    assert_equal 'AI Agent', first['primary_topic_name']
    assert_equal 'ai-agent', first['primary_topic_slug']
    assert_equal 5, first['sidebar_topic_tutorials'].length
    assert_equal 8, first['resolved_related_tutorials'].length
    assert_equal %w[art-2 art-3], first['resolved_related_tutorials'].first(2).map { |r| r['slug'] }
    refute_includes first['resolved_related_tutorials'].map { |r| r['slug'] }, 'art-1'
  end
end
