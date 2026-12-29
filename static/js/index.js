/* ==========================================================================
   RINFD Project Page Interactive Controls
   - Multi-instance responsive Carousels (arrows, pagination dots, swipe, autoplay)
   - Tabbed Benchmark & Ablation Switchers
   - Full-resolution Figure Lightbox
   - One-click BibTeX Copy
   ========================================================================== */

document.addEventListener('DOMContentLoaded', () => {
  // 1. Initialize all Carousels
  document.querySelectorAll('[data-carousel]').forEach((carouselEl) => {
    const track = carouselEl.querySelector('.carousel-track');
    const slides = Array.from(carouselEl.querySelectorAll('.carousel-slide'));
    const prevBtn = carouselEl.querySelector('.carousel-nav.prev');
    const nextBtn = carouselEl.querySelector('.carousel-nav.next');
    const dotsContainer = carouselEl.querySelector('.carousel-dots');
    const autoplayMs = parseInt(carouselEl.dataset.autoplay || '0', 10);

    if (!track || slides.length === 0) return;

    let currentIndex = 0;
    let timer = null;

    // Build pagination dots
    const dots = slides.map((_, idx) => {
      const dot = document.createElement('button');
      dot.type = 'button';
      dot.className = 'carousel-dot' + (idx === 0 ? ' is-active' : '');
      dot.setAttribute('aria-label', `Go to slide ${idx + 1}`);
      dot.addEventListener('click', () => goTo(idx));
      dotsContainer.appendChild(dot);
      return dot;
    });

    function goTo(index) {
      currentIndex = (index + slides.length) % slides.length;
      track.style.transform = `translateX(-${currentIndex * 100}%)`;
      dots.forEach((d, i) => d.classList.toggle('is-active', i === currentIndex));
    }

    if (prevBtn) prevBtn.addEventListener('click', () => goTo(currentIndex - 1));
    if (nextBtn) nextBtn.addEventListener('click', () => goTo(currentIndex + 1));

    // Touch swipe support
    let touchStartX = 0;
    track.addEventListener('touchstart', (e) => {
      touchStartX = e.changedTouches[0].screenX;
    }, { passive: true });
    track.addEventListener('touchend', (e) => {
      const dx = e.changedTouches[0].screenX - touchStartX;
      if (Math.abs(dx) > 42) {
        goTo(dx < 0 ? currentIndex + 1 : currentIndex - 1);
      }
    }, { passive: true });

    // Optional autoplay (ProbeGen style, pauses on hover)
    function startAutoplay() {
      if (autoplayMs > 0 && slides.length > 1) {
        stopAutoplay();
        timer = setInterval(() => goTo(currentIndex + 1), autoplayMs);
      }
    }
    function stopAutoplay() {
      if (timer) {
        clearInterval(timer);
        timer = null;
      }
    }

    carouselEl.addEventListener('mouseenter', stopAutoplay);
    carouselEl.addEventListener('mouseleave', startAutoplay);
    startAutoplay();
  });

  // 2. Initialize Tab Groups
  document.querySelectorAll('[data-tabs]').forEach((tabGroup) => {
    const buttons = Array.from(tabGroup.querySelectorAll('.tab-btn'));
    const targetScope = document.getElementById(tabGroup.dataset.tabs);
    if (!targetScope) return;
    const panels = Array.from(targetScope.querySelectorAll(':scope > .tab-panel'));

    buttons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const targetId = btn.dataset.target;
        buttons.forEach((b) => b.classList.toggle('is-active', b === btn));
        panels.forEach((p) => p.classList.toggle('is-active', p.id === targetId));
      });
    });
  });

  // 3. Initialize Click-to-Zoom Lightbox
  const lightbox = document.getElementById('image-lightbox');
  const lightboxImg = document.getElementById('lightbox-img');
  const lightboxClose = document.getElementById('lightbox-close');

  if (lightbox && lightboxImg) {
    document.querySelectorAll('[data-zoomable]').forEach((img) => {
      img.addEventListener('click', () => {
        lightboxImg.src = img.src;
        lightboxImg.alt = img.alt || 'Zoomed figure';
        lightbox.classList.add('is-open');
      });
    });

    const closeLightbox = () => {
      lightbox.classList.remove('is-open');
      lightboxImg.src = '';
    };

    lightbox.addEventListener('click', closeLightbox);
    if (lightboxClose) lightboxClose.addEventListener('click', closeLightbox);
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && lightbox.classList.contains('is-open')) {
        closeLightbox();
      }
    });
  }

  // 4. Copy BibTeX Button
  const copyBtn = document.getElementById('copy-bibtex-btn');
  const bibtexCode = document.getElementById('bibtex-code');
  if (copyBtn && bibtexCode) {
    copyBtn.addEventListener('click', async () => {
      const text = bibtexCode.innerText.trim();
      try {
        await navigator.clipboard.writeText(text);
      } catch (_) {
        const ta = document.createElement('textarea');
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
      }
      const label = copyBtn.querySelector('span');
      const original = label.textContent;
      copyBtn.classList.add('is-copied');
      label.textContent = 'Copied!';
      setTimeout(() => {
        copyBtn.classList.remove('is-copied');
        label.textContent = original;
      }, 1800);
    });
  }
});
