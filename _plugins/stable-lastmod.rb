require 'open3'
require 'time'

module Jekyll
  class StableLastmodGenerator < Generator
    ISO_8601_PATTERN = /\A\d{4}-\d{2}-\d{2}T/.freeze

    safe true
    priority :low

    def generate(site)
      git_dates = build_git_date_indexes(site)

      site_items(site).each do |item|
        # For tutorial sitemap lastmod, avoid bulk git commit timestamps (e.g., site-wide
        # title/math batch edits) that make hundreds of URLs share the exact same second.
        # Prefer explicit lastmod/last_modified_at, otherwise use the article's true publish date.
        published = manual_published(item)
        published ||= git_date(item, git_dates[:earliest])
        item.data['seo_published'] = published if published
        item.data['date'] = published if tutorial?(item) && !item.data.key?('date') && published

        lastmod = manual_lastmod(item)
        if tutorial?(item)
          sitemap_lastmod = lastmod || published || explicit_date(item) || file_mtime(item, site.source)
          item.data['sitemap_lastmod'] = sitemap_lastmod if sitemap_lastmod
        end
        lastmod ||= git_date(item, git_dates[:latest])
        lastmod ||= file_mtime(item, site.source)
        lastmod ||= explicit_date(item)

        item.data['seo_lastmod'] = lastmod if lastmod
        if tutorial?(item)
          item.data['navigation_lastmod'] = navigation_lastmod(item, site, lastmod)
        end
      end
    end

    private

    # An SEO-only title experiment must not reorder previous/next article links.
    # Keep sitemap/JSON-LD lastmod truthful; freeze only the navigation date.
    def navigation_lastmod(item, site, lastmod)
      baselines = site.data.fetch('seo_title_navigation_baseline', {})
      unless baselines.is_a?(Hash)
        raise Jekyll::Errors::FatalException, 'SEO title navigation baseline must be a mapping'
      end
      value = baselines[relative_path_for(item)]
      return lastmod if value.nil?

      parse_time(value) || raise(Jekyll::Errors::FatalException,
                                "Invalid SEO title navigation baseline: #{relative_path_for(item)}")
    end

    def site_items(site)
      site.pages + site.collections.values.flat_map(&:docs)
    end

    def build_git_date_indexes(site)
      relative_paths = site_items(site)
        .filter_map { |item| relative_path_for(item) if source_file?(item, site.source) }
        .uniq

      return empty_git_dates if relative_paths.empty?

      stdout, status = Open3.capture2(
        'git',
        '-C',
        site.source,
        '-c',
        'core.quotepath=false',
        'log',
        '--format=%cI',
        '--name-only',
        '--',
        *relative_paths
      )

      unless status.success?
        Jekyll.logger.warn('stable-lastmod:', 'failed to read git history, falling back to file mtimes')
        return empty_git_dates
      end

      parse_git_log(stdout)
    end

    def parse_git_log(output)
      current_timestamp = nil
      latest = {}
      earliest = {}

      output.each_line do |line|
        value = line.strip
        next if value.empty?

        if value.match?(ISO_8601_PATTERN)
          current_timestamp = parse_time(value)
          next
        end

        next unless current_timestamp

        latest[value] ||= current_timestamp
        earliest[value] = current_timestamp
      end

      { latest: latest, earliest: earliest }
    end

    def empty_git_dates
      { latest: {}, earliest: {} }
    end

    def manual_lastmod(item)
      parse_time(item.data['lastmod']) ||
        parse_time(item.data['last_modified_at']) ||
        parse_time(item.data['last_updated'])
    end

    def manual_published(item)
      parse_time(item.data['published_at']) ||
        parse_time(item.data['published']) ||
        explicit_date(item)
    end

    def git_date(item, index)
      relative_path = relative_path_for(item)
      return unless relative_path

      index[relative_path]
    end

    def tutorial?(item)
      item.respond_to?(:collection) && item.collection&.label == 'tutorials'
    end

    def file_mtime(item, site_source)
      source_path = source_path_for(item, site_source)
      return unless source_path && File.exist?(source_path)

      File.mtime(source_path)
    end

    def explicit_date(item)
      return unless item.data.key?('date')

      parse_time(item.data['date'])
    end

    def source_file?(item, site_source)
      source_path = source_path_for(item, site_source)
      source_path && File.exist?(source_path)
    end

    def relative_path_for(item)
      return item.relative_path if item.respond_to?(:relative_path) && item.relative_path
      return item.path if item.respond_to?(:path) && item.path

      nil
    end

    def source_path_for(item, site_source)
      return item.path if item.respond_to?(:path) && item.path && File.absolute_path(item.path) == item.path

      relative_path = relative_path_for(item)
      return unless relative_path

      File.join(site_source, relative_path)
    end

    def parse_time(value)
      return if value.nil? || value.to_s.strip.empty?
      return value if value.respond_to?(:iso8601)

      Time.parse(value.to_s)
    rescue ArgumentError
      nil
    end
  end
end
