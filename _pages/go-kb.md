---
layout: default
permalink: /go/kb/
title: AI 大模型知识库入口
seo_title: AI 大模型知识库入口 | AI前沿分享
description: AI前沿分享完整知识库统一入口页，汇总大模型、AI Agent、RAG、多模态与具身智能的结构化论文解读、专题路线与延伸资料。
sitemap: false
---
{%- assign promo = site.promo -%}
{%- assign raw_target = promo.target_url | default: '/guides/' | strip -%}
{%- if raw_target contains '://' -%}
  {%- assign resolved_target = raw_target -%}
{%- else -%}
  {%- assign resolved_target = raw_target | relative_url -%}
{%- endif -%}

<section class="kb-go-landing" aria-labelledby="kb-go-title">
  <h1 id="kb-go-title" class="kb-go-landing__title">{{ promo.sidebar_title | default: 'AI 大模型知识库' | escape }}</h1>
  <p class="kb-go-landing__desc">
    {%- if promo and promo.enabled -%}
      正在为您跳转至完整知识库页面；如浏览器未自动跳转，请点击下方按钮继续。
    {%- else -%}
      完整知识库独立入口即将开放。当前可先浏览站内专题阅读路线与论文主题导航。
    {%- endif -%}
  </p>
  <div class="kb-go-landing__actions">
    <a id="kb-go-target-link" class="kb-go-landing__btn" href="{{ resolved_target | escape }}">
      {{- promo.sidebar_cta | default: '前往专题阅读路线' | escape -}}
    </a>
    <a class="kb-go-landing__secondary" href="{{ '/topics/' | relative_url }}">浏览全站主题导航</a>
  </div>
</section>

{% if promo and promo.enabled and raw_target != '' and raw_target != '/go/kb/' %}
<script>
  (function () {
    var baseTarget = {{ resolved_target | jsonify }};
    var search = window.location.search || "";
    var dest = baseTarget;
    if (search) {
      dest = baseTarget + (baseTarget.indexOf("?") >= 0 ? "&" : "?") + search.slice(1);
    }
    var link = document.getElementById("kb-go-target-link");
    if (link) link.href = dest;
    window.location.replace(dest);
  })();
</script>
{% endif %}
