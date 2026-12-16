(function () {
  var tocNav = document.querySelector("[data-tutorial-toc]");
  if (!tocNav) return;

  var links = Array.prototype.slice.call(tocNav.querySelectorAll(".tutorial-toc__link[data-toc-target]"));
  if (!links.length) return;

  var targets = [];
  links.forEach(function (link) {
    var id = link.getAttribute("data-toc-target");
    var el = id ? document.getElementById(id) : null;
    if (el) {
      targets.push({ id: id, el: el, link: link });
    }
  });
  if (!targets.length) return;

  var activeId = null;

  function setActive(id) {
    if (!id || id === activeId) return;
    activeId = id;
    links.forEach(function (link) {
      var isCurrent = link.getAttribute("data-toc-target") === id;
      link.classList.toggle("is-active", isCurrent);
      if (isCurrent) {
        link.setAttribute("aria-current", "location");
      } else {
        link.removeAttribute("aria-current");
      }
    });
  }

  function updateActiveByScroll() {
    var offset = 112;
    var current = targets[0].id;
    for (var i = 0; i < targets.length; i++) {
      var rect = targets[i].el.getBoundingClientRect();
      if (rect.top <= offset) {
        current = targets[i].id;
      } else {
        break;
      }
    }
    setActive(current);
  }

  links.forEach(function (link) {
    link.addEventListener("click", function (event) {
      var id = link.getAttribute("data-toc-target");
      var target = id ? document.getElementById(id) : null;
      if (!target) return;
      event.preventDefault();
      var y = target.getBoundingClientRect().top + window.pageYOffset - 88;
      window.scrollTo({ top: Math.max(0, y), behavior: "smooth" });
      if (history.replaceState) {
        history.replaceState(null, "", "#" + id);
      }
      setActive(id);
    });
  });

  var ticking = false;
  window.addEventListener(
    "scroll",
    function () {
      if (ticking) return;
      ticking = true;
      window.requestAnimationFrame(function () {
        updateActiveByScroll();
        ticking = false;
      });
    },
    { passive: true }
  );

  updateActiveByScroll();
})();
