require 'date'
require 'nokogiri'
require 'time'
require 'uri'

module Jekyll
  class TutorialPresentationGenerator < Generator
    ARXIV_ID = /(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?\/\d{7})(?:v\d+)?/.freeze
    ARXIV_URL = %r{https?://arxiv\.org/abs/(#{ARXIV_ID})}.freeze

    safe true
    priority :normal

    def generate(site)
      site.collections.fetch('tutorials').docs.each do |document|
        data = document.data
        declared = data['arxiv_id'].to_s
        openreview = declared.match(/\Aopenreview:([A-Za-z0-9_-]+)\z/)
        links = document.content.scan(ARXIV_URL).flatten
        identifier = links.find { |value| base_id(value) == base_id(declared) } || declared
        identifier = links.first if identifier.to_s.empty?
        identifier = nil unless identifier.to_s.match?(/\A#{ARXIV_ID}\z/)
        source = data['paper_url'] || ("https://arxiv.org/abs/#{identifier}" if identifier)
        source ||= "https://openreview.net/forum?id=#{openreview[1]}" if openreview
        if data['source_url'] && declared.empty?
          begin
            uri = URI.parse(data['source_url'])
            unless uri.is_a?(URI::HTTPS) && uri.host && !uri.userinfo
              raise URI::InvalidURIError
            end
          rescue URI::InvalidURIError
            raise Errors::FatalException, "invalid source_url: #{data['source_url']}"
          end
          source = data['source_url']
          data['source_is_article'] = true
        end
        if source
          match = source.match(/\A#{ARXIV_URL}\z/)
          openreview_source = openreview && source == "https://openreview.net/forum?id=#{openreview[1]}"
          unless data['source_is_article'] || openreview_source || (match && (declared.empty? || base_id(match[1]) == base_id(declared)))
            raise Errors::FatalException, "invalid or mismatched paper_url: #{source}"
          end
          data['paper_url'] = source.sub('http:', 'https:')
          key = openreview ? declared : (base_id(match[1]) if match)
          facts = key ? site.data.fetch('paper_metadata', {}).fetch(key, {}) : {}
          published = data['paper_published'] || facts['published']
          if published
            begin
              data['paper_published'] = Date.iso8601(published.to_s).iso8601
            rescue ArgumentError
              raise Errors::FatalException, "invalid paper_published for #{source}: #{published}"
            end
          end
        end
        title = data['seo_title'] || data['title']
        heading = document.content[/^\#{1,2}\s+([^\n]+)/, 1].to_s.strip
        if !title.to_s.match?(/\p{Han}/) && heading.match?(/\p{Han}/) && heading.length >= 6
          title = heading.gsub(/[*`]/, '')
        end
        data['display_title'] = title
        data['article_has_math'] = document.content.match?(/\$|\\[\[(]/)
      end

      populate_tutorial_links(site)
    end

    private

    def base_id(value)
      value.to_s.sub(/v\d+\z/, '')
    end

    def populate_tutorial_links(site)
      docs = site.collections.fetch('tutorials').docs
      return if docs.empty?

      topic_configs = Array(site.config['tutorial_topics']).each_with_object({}) do |cfg, map|
        map[cfg['name']] = cfg if cfg.is_a?(Hash) && cfg['name']
      end

      by_slug = {}
      by_topic = Hash.new { |h, k| h[k] = [] }
      docs.each do |doc|
        slug = doc_slug(doc)
        by_slug[slug] = doc if slug
        Array(doc.data['topics']).each do |topic_name|
          by_topic[topic_name] << doc
        end
      end

      by_topic.each_value do |list|
        list.sort_by! { |doc| [-doc_sort_ts(doc), doc.url.to_s] }
      end
      sorted_all = docs.sort_by { |doc| [-doc_sort_ts(doc), doc.url.to_s] }

      docs.each do |doc|
        slug = doc_slug(doc)
        topics = Array(doc.data['topics'])
        primary_topic = topics.first
        primary_cfg = primary_topic ? topic_configs[primary_topic] : nil
        doc.data['primary_topic_name'] = primary_topic if primary_topic
        doc.data['primary_topic_slug'] = primary_cfg['slug'] if primary_cfg

        # Sidebar: 5 featured/recent tutorials in primary topic (excluding self)
        sidebar_pool = primary_topic ? by_topic[primary_topic] : sorted_all
        sidebar_docs = []
        sidebar_seen = { slug => true }
        sidebar_pool.each do |cand|
          cslug = doc_slug(cand)
          next if !cslug || sidebar_seen[cslug]

          sidebar_seen[cslug] = true
          sidebar_docs << cand
          break if sidebar_docs.length >= 5
        end
        if sidebar_docs.length < 5
          sorted_all.each do |cand|
            cslug = doc_slug(cand)
            next if !cslug || sidebar_seen[cslug]

            sidebar_seen[cslug] = true
            sidebar_docs << cand
            break if sidebar_docs.length >= 5
          end
        end
        doc.data['sidebar_topic_tutorials'] = sidebar_docs.map { |d| tutorial_link_summary(d) }

        # End-of-article related tutorials: preserve curated frontmatter entries first,
        # then expand to 8 using shared topics + tag/keyword overlap + recency.
        related_docs = []
        related_seen = { slug => true }
        Array(doc.data['related_tutorials']).each do |rel_slug|
          cand = by_slug[rel_slug.to_s]
          next unless cand
          cslug = doc_slug(cand)
          next if !cslug || related_seen[cslug]

          related_seen[cslug] = true
          related_docs << cand
          break if related_docs.length >= 8
        end

        if related_docs.length < 8
          doc_tags = normalized_tokens(doc.data['tags'])
          doc_topics = topics
          candidates = topics.flat_map { |t| by_topic[t] }.uniq
          candidates = sorted_all if candidates.length < 16

          scored = []
          candidates.each do |cand|
            cslug = doc_slug(cand)
            next if !cslug || related_seen[cslug]

            cand_topics = Array(cand.data['topics'])
            shared_topics = (doc_topics & cand_topics).length
            primary_match = (primary_topic && cand_topics.include?(primary_topic)) ? 1 : 0
            cand_tags = normalized_tokens(cand.data['tags'])
            shared_tags = doc_tags.empty? || cand_tags.empty? ? 0 : (doc_tags & cand_tags).length
            # Light de-dup penalty against sidebar picks so bottom 8 adds fresh internal links
            sidebar_penalty = sidebar_seen[cslug] ? -1 : 0
            score = shared_tags * 6 + primary_match * 4 + shared_topics * 3 + sidebar_penalty
            scored << [score, doc_sort_ts(cand), cand]
          end

          scored.sort_by! { |score, ts, cand| [-score, -ts, cand.url.to_s] }
          scored.each do |_score, _ts, cand|
            cslug = doc_slug(cand)
            next if related_seen[cslug]

            related_seen[cslug] = true
            related_docs << cand
            break if related_docs.length >= 8
          end
        end

        if related_docs.length < 8
          sorted_all.each do |cand|
            cslug = doc_slug(cand)
            next if !cslug || related_seen[cslug]

            related_seen[cslug] = true
            related_docs << cand
            break if related_docs.length >= 8
          end
        end

        doc.data['resolved_related_tutorials'] = related_docs.map { |d| tutorial_link_summary(d) }
      end
    end

    def doc_slug(doc)
      return doc.basename_without_ext if doc.respond_to?(:basename_without_ext) && doc.basename_without_ext
      return doc.data['slug'] if doc.data['slug']

      path = doc.respond_to?(:path) ? doc.path.to_s : ''
      return File.basename(path, '.md') unless path.empty?

      nil
    end

    def doc_sort_ts(doc)
      val = doc.data['published_at'] || doc.data['seo_published'] || doc.data['paper_published'] || doc.data['date']
      return val.to_time.to_f if val.respond_to?(:to_time)
      return 0.0 if val.nil? || val.to_s.strip.empty?

      Time.parse(val.to_s).to_f
    rescue ArgumentError
      0.0
    end

    def normalized_tokens(tags)
      Array(tags).map { |t| t.to_s.downcase.strip }.reject(&:empty?)
    end

    def tutorial_link_summary(doc)
      raw_title = (doc.data['display_title'] || doc.data['seo_title'] || doc.data['title']).to_s
      clean_title = raw_title.gsub('$', '').gsub(/<[^>]+>/, '').strip
      {
        'slug' => doc_slug(doc),
        'url' => doc.url,
        'title' => clean_title,
        'topics' => Array(doc.data['topics'])
      }
    end
  end

  module TutorialPresentationFilter
    def with_paper_information(html, information)
      fragment = Nokogiri::HTML::DocumentFragment.parse(html.to_s)
      return fragment.to_html if fragment.at_css('.paper-information') || information.to_s.strip.empty?

      anchor = fragment.at_css('p.paper-original-title') || fragment.at_css('h1')
      anchor&.add_next_sibling(Nokogiri::HTML::DocumentFragment.parse(information.to_s))
      fragment.to_html
    end

    def ensure_heading_anchors(html)
      fragment = Nokogiri::HTML::DocumentFragment.parse(html.to_s)
      used_ids = {}
      fragment.css('[id]').each do |node|
        id_val = node['id'].to_s.strip
        used_ids[id_val] = true unless id_val.empty?
      end

      index = 0
      fragment.css('h2, h3').each do |heading|
        existing = heading['id'].to_s.strip
        next unless existing.empty?

        index += 1
        base = heading.text.strip.downcase
                      .gsub(/[^\p{Han}\p{Alnum}\s-]/, '')
                      .gsub(/\s+/, '-')
                      .gsub(/\A-+|-+\z/, '')
        base = "sec-#{index}" if base.empty?
        candidate = base
        suffix = 2
        while used_ids[candidate]
          candidate = "#{base}-#{suffix}"
          suffix += 1
        end
        heading['id'] = candidate
        used_ids[candidate] = true
      end
      fragment.to_html
    end

    def extract_tutorial_toc(html)
      fragment = Nokogiri::HTML::DocumentFragment.parse(html.to_s)
      items = []
      fragment.css('h2, h3').each do |heading|
        id_val = heading['id'].to_s.strip
        text = heading.text.gsub(/\s+/, ' ').strip
        next if id_val.empty? || text.empty?

        items << {
          'id' => id_val,
          'text' => text,
          'level' => heading.name.downcase == 'h3' ? 3 : 2
        }
      end
      items
    end

    def with_promo_tldr(html, promo_html)
      return html.to_s if promo_html.to_s.strip.empty?

      fragment = Nokogiri::HTML::DocumentFragment.parse(html.to_s)
      return fragment.to_html if fragment.at_css('.kb-promo-tldr')

      tldr_heading = fragment.css('h2, h3').find do |node|
        node.text.strip.match?(/\A(?:TL;?DR|核心结论|一句话总结)\b/i)
      end

      anchor = nil
      if tldr_heading
        cursor = tldr_heading.next_element
        while cursor && !cursor.name.match?(/\Ah[1-6]\z/i)
          anchor = cursor
          break if %w[p ul ol blockquote].include?(cursor.name.downcase)
          cursor = cursor.next_element
        end
        anchor ||= tldr_heading
      else
        anchor = fragment.at_css('.paper-information') || fragment.at_css('p.paper-original-title') || fragment.at_css('h1')
      end

      if anchor
        anchor.add_next_sibling(Nokogiri::HTML::DocumentFragment.parse(promo_html.to_s))
      end
      fragment.to_html
    end
  end
end

Liquid::Template.register_filter(Jekyll::TutorialPresentationFilter)
