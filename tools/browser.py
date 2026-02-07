from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional, List, Any
import os

from playwright.sync_api import Browser, Page, sync_playwright


@dataclass
class Observation:
    url: str
    title: str
    screenshot_png: bytes
    viewport: Dict[str, int]
    interaction_map: Optional[List[Dict[str, Any]]] = None


class BrowserSession:
    def __init__(
        self,
        headed: bool = False,
        slow_mo_ms: int = 0,
        action_delay_ms: int = 250,
        user_data_dir: Optional[str] = None,
    ) -> None:
        self._playwright = None
        self._browser: Optional[Browser] = None
        self._page: Optional[Page] = None
        self._headed = headed
        self._slow_mo_ms = slow_mo_ms
        self._action_delay_s = action_delay_ms / 1000.0
        self._user_data_dir = user_data_dir

    def start(self, url: str) -> None:
        self._playwright = sync_playwright().start()
        if self._user_data_dir:
            os.makedirs(self._user_data_dir, exist_ok=True)
            context = self._playwright.chromium.launch_persistent_context(
                user_data_dir=self._user_data_dir,
                headless=not self._headed,
                slow_mo=self._slow_mo_ms,
                viewport={"width": 1280, "height": 720},
            )
            self._browser = context.browser
            self._page = context.pages[0] if context.pages else context.new_page()
        else:
            self._browser = self._playwright.chromium.launch(headless=not self._headed, slow_mo=self._slow_mo_ms)
            self._page = self._browser.new_page(viewport={"width": 1280, "height": 720})
        self._page.goto(url, wait_until="domcontentloaded")

    def close(self) -> None:
        if self._browser:
            self._browser.close()
        if self._playwright:
            self._playwright.stop()

    @property
    def page(self) -> Page:
        if not self._page:
            raise RuntimeError("Browser not started")
        return self._page

    def observe(self, include_interaction_map: bool = False) -> Observation:
        page = self.page
        viewport = page.viewport_size or {"width": 1280, "height": 720}
        time.sleep(1.0)
        try:
            title = page.title()
        except Exception:
            try:
                page.wait_for_load_state("domcontentloaded", timeout=3000)
                title = page.title()
            except Exception:
                title = ""
        png = page.screenshot(full_page=False)
        interaction_map = None
        if include_interaction_map:
            try:
                interaction_map = self._collect_interaction_map()
            except Exception:
                interaction_map = []
        return Observation(
            url=page.url,
            title=title,
            screenshot_png=png,
            viewport=viewport,
            interaction_map=interaction_map,
        )

    def wait_for_idle(self, timeout_ms: int = 8000) -> None:
        page = self.page
        try:
            page.wait_for_load_state("networkidle", timeout=timeout_ms)
        except Exception:
            try:
                page.wait_for_load_state("domcontentloaded", timeout=timeout_ms)
            except Exception:
                pass
        self._delay()

    def back(self) -> None:
        page = self.page
        page.go_back(wait_until="domcontentloaded")
        self._delay()

    def press_key(self, key: str) -> None:
        self.page.keyboard.press(key)
        self._delay()

    def type_text(self, text: str) -> None:
        self.page.keyboard.type(text, delay=20)
        self._delay()
        time.sleep(0.2)

    def scroll(self, direction: str, amount: int = 400) -> None:
        sign = 1 if direction == "down" else -1
        self.page.mouse.wheel(0, sign * amount)
        self._delay()

    def click_point(self, x: int, y: int) -> None:
        self._ensure_in_viewport(x, y)
        self.page.mouse.click(x, y)
        self._delay()

    def _ensure_in_viewport(self, x: int, y: int) -> None:
        viewport = self.page.viewport_size or {"width": 1280, "height": 720}
        width = viewport["width"]
        height = viewport["height"]
        if x < 0 or x > width or y < 0 or y > height:
            self.scroll("down", 500)
            time.sleep(0.1)

    def _delay(self) -> None:
        if self._action_delay_s > 0:
            time.sleep(self._action_delay_s)

    def _collect_interaction_map(self) -> List[Dict[str, Any]]:
        page = self.page
        script = """
        () => {
          const maxItems = 150;
          const items = [];
          const norm = (s) => (s || "").replace(/\\s+/g, " ").trim();
          const truncate = (s, n) => (s && s.length > n ? s.slice(0, n) : s);
          const inViewport = (r) => r.bottom > 0 && r.right > 0 && r.top < window.innerHeight && r.left < window.innerWidth;
          const isVisible = (el) => {
            const style = window.getComputedStyle(el);
            if (!style || style.display === "none" || style.visibility === "hidden" || style.opacity === "0") return false;
            if (style.pointerEvents === "none") return false;
            const rect = el.getBoundingClientRect();
            if (!rect || rect.width < 2 || rect.height < 2) return false;
            if (!inViewport(rect)) return false;
            return true;
          };
          const push = (item) => {
            if (items.length < maxItems) items.push(item);
          };
          const labelTextFor = (el) => {
            try {
              if (el.labels && el.labels.length) {
                const t = Array.from(el.labels).map(l => norm(l.innerText || l.textContent || "")).filter(Boolean).join(" ");
                return truncate(t, 80);
              }
            } catch (e) {}
            return null;
          };
          const getUniqueSelector = (el) => {
            if (!el) return "";
            if (el.id) {
              return `#${CSS.escape(el.id)}`;
            }
            const testId = el.getAttribute("data-testid") || el.getAttribute("data-test");
            if (testId) {
              return `[data-testid="${CSS.escape(testId)}"]`;
            }
            if (el.name && el.tagName.toLowerCase() === "input") {
              const nameSelector = `input[name="${CSS.escape(el.name)}"]`;
              if (document.querySelectorAll(nameSelector).length === 1) return nameSelector;
            }
            const classes = Array.from(el.classList || []).filter(cls => !cls.match(/^(js-|css-|_|[a-f0-9]{6,})/));
            if (classes.length > 0) {
              const tag = el.tagName.toLowerCase();
              const classSelector = `${tag}.${classes.join(".")}`;
              if (document.querySelectorAll(classSelector).length === 1) return classSelector;
            }
            const tag = el.tagName.toLowerCase();
            const parent = el.parentElement;
            if (parent) {
              const siblings = Array.from(parent.children || []);
              const index = siblings.indexOf(el) + 1;
              const parentSelector = parent.id ? `#${CSS.escape(parent.id)}` : parent.tagName.toLowerCase();
              return `${parentSelector} > ${tag}:nth-child(${index})`;
            }
            return tag;
          };
          const all = Array.from(document.querySelectorAll("a, button, input, textarea, [role='button'], [role='link'], [role='textbox'], [role='searchbox']"));
          for (const el of all) {
            if (items.length >= maxItems) break;
            if (!isVisible(el)) continue;
            const tag = el.tagName.toLowerCase();
            const roleAttr = (el.getAttribute("role") || "").toLowerCase();
            let kind = null;
            let role = null;
            if (tag === "a" || roleAttr === "link") {
              kind = "link";
              role = "link";
              const text = truncate(norm(el.innerText || el.textContent || ""), 80);
              const ariaLabel = truncate(norm(el.getAttribute("aria-label") || ""), 80);
              if (!text && !ariaLabel) continue;
              const href = el.getAttribute("href") || "";
              push({
                kind,
                role,
                text: text || null,
                aria_label: ariaLabel || null,
                href: href || null,
                selector: getUniqueSelector(el) || null,
              });
              continue;
            }
            if (tag === "button" || roleAttr === "button") {
              kind = "button";
              role = "button";
              const text = truncate(norm(el.innerText || el.textContent || ""), 80);
              const ariaLabel = truncate(norm(el.getAttribute("aria-label") || ""), 80);
              if (!text && !ariaLabel) continue;
              push({
                kind,
                role,
                text: text || null,
                aria_label: ariaLabel || null,
                selector: getUniqueSelector(el) || null,
              });
              continue;
            }
            if (tag === "input" || tag === "textarea" || roleAttr === "textbox" || roleAttr === "searchbox") {
              kind = "textbox";
              role = "textbox";
              const ariaLabel = truncate(norm(el.getAttribute("aria-label") || ""), 80);
              const placeholder = truncate(norm(el.getAttribute("placeholder") || ""), 80);
              let label = labelTextFor(el);
              const type = tag === "textarea" ? "textarea" : (el.getAttribute("type") || "text");
              if (!ariaLabel && !placeholder && !label && (type === "search" || roleAttr === "searchbox")) {
                label = "Search";
              }
              if (!ariaLabel && !placeholder && !label) continue;
              push({
                kind,
                role,
                text: null,
                aria_label: ariaLabel || null,
                placeholder: placeholder || null,
                label: label || null,
                name: label || placeholder || ariaLabel || null,
                type,
                selector: getUniqueSelector(el) || null,
              });
              continue;
            }
          }
          return items;
        }
        """
        return page.evaluate(script)
