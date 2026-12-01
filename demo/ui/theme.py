"""Gradio theme and <head> for the demo. All values come from the tokens in global.css."""

from pathlib import Path

import gradio as gr

HERE = Path(__file__).parent
GLOBAL_CSS = HERE.parents[1] / "frontend" / "src" / "styles" / "global.css"

# The page's own HTML buttons press hidden Gradio buttons (data-go="scan" -> #go-scan),
# pick titles (#pick-<turn>-<n>) open the details screen, and photos dropped on the
# drop zone go to the Gradio upload button's file input. Nothing else needs JavaScript.
SCRIPT = """
(() => {
  const press = id => { const el = document.getElementById(id); if (el) (el.matches('button') ? el : el.querySelector('button'))?.click(); };
  document.addEventListener('click', e => {
    const t = e.target.closest('[data-go], a[href*="#pick-"]');
    if (!t) return;
    e.preventDefault();
    if (!t.dataset.go) { window.winePick = t.getAttribute('href').split('#pick-')[1]; press('go-pick'); return; }
    press('go-' + t.dataset.go);
    const target = t.dataset.scroll;
    if (!target) { window.scrollTo(0, 0); return; }
    let tries = 40;
    const timer = setInterval(() => {
      const el = document.getElementById(target);
      if (el && el.offsetParent) { el.scrollIntoView(); clearInterval(timer); } else if (!--tries) clearInterval(timer);
    }, 50);
  });
  const zone = e => e.target.closest && e.target.closest('#dropzone');
  document.addEventListener('dragover', e => { if (zone(e)) e.preventDefault(); });
  document.addEventListener('drop', e => {
    if (!zone(e) || !e.dataTransfer.files.length) return;
    e.preventDefault(); e.stopPropagation();
    const input = zone(e).querySelector('input[type=file]');
    input.files = e.dataTransfer.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }, true);
})();
"""


def head() -> str:
    """Inject custom CSS, JavaScript, and favicon into the head."""
    css = "\n".join(
        p.read_text(encoding="utf-8")
        for p in (GLOBAL_CSS, HERE / "gradio_overrides.css")
    )

    return f"""
        <style>{css}</style>
        <script>{SCRIPT}</script>

        <script>
            document.querySelectorAll('link[rel*="icon"]')
                .forEach(el => el.remove());

            const favicon = document.createElement('link');
            favicon.rel = 'icon';
            favicon.type = 'image/png';
            favicon.href = '/favicon.ico?v=2';
            document.head.appendChild(favicon);
        </script>
    """


def _scale(token: str) -> gr.themes.Color:
    return gr.themes.Color(*[f"var({token})"] * 11)


def theme() -> gr.themes.Base:
    t = gr.themes.Base(
        primary_hue=_scale("--color-plum"),
        secondary_hue=_scale("--color-olive"),
        neutral_hue=_scale("--color-stone"),
        font=["var(--font-body)"],
        font_mono=["var(--font-mono)"],
    ).set(
        body_background_fill="var(--color-ivory)",
        body_text_color="var(--color-charcoal)",
        body_text_color_subdued="var(--color-olive)",
        background_fill_primary="var(--color-ivory)",
        background_fill_secondary="var(--color-stone)",
        block_background_fill="transparent",
        block_border_width="0px",
        block_shadow="none",
        block_radius="var(--radius-lg)",
        block_padding="0px",
        button_large_radius="var(--radius-md)",
        button_medium_radius="var(--radius-md)",
        button_small_radius="var(--radius-md)",
        button_primary_background_fill="var(--color-plum)",
        button_primary_background_fill_hover="var(--color-plum-hover)",
        button_primary_text_color="var(--color-ivory)",
        button_secondary_background_fill="var(--color-olive)",
        button_secondary_background_fill_hover="var(--color-olive-hover)",
        button_secondary_text_color="var(--color-ivory)",
        button_secondary_text_color_hover="var(--color-ivory)",
        input_background_fill="transparent",
        input_border_width="0px",
    )
    for name in [
        n for n in vars(t) if n.endswith("_dark")
    ]:  # the design has no dark mode
        setattr(t, name, getattr(t, name[: -len("_dark")], getattr(t, name)))
    return t
