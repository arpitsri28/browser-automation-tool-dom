from __future__ import annotations

from typing import Any, Dict, List

from langgraph.graph import END, StateGraph

from agent.state import AgentState, Stage
from tools.browser import BrowserSession
from tools.extractor import ReleaseExtractor
from tools.validator import Validator
from tools.vision import Action, VisionClient
from utils.logging import log_event
from utils.trace import TraceWriter


def build_graph(
    browser: BrowserSession,
    vision: VisionClient,
    validator: Validator,
    extractor: ReleaseExtractor,
    tracer: TraceWriter,
    logger,
):
    graph = StateGraph(dict)

    def observe_node(state_dict: Dict[str, Any]) -> Dict[str, Any]:
        state = AgentState.model_validate(state_dict)
        obs = browser.observe(include_interaction_map=True)
        state.current_url = obs.url
        state.page_title = obs.title
        state.last_png_bytes = obs.screenshot_png
        state.last_png_bytes_raw = obs.screenshot_png
        if state.current_url:
            if "/releases" in state.current_url:
                state.stage = Stage.RELEASES
            elif "/search" in state.current_url:
                state.stage = Stage.SEARCH_RESULTS
            elif state.target_repo and state.target_repo.lower() in state.current_url.lower():
                state.stage = Stage.REPO
        state.interaction_map = obs.interaction_map or []
        if state.step_count == 0 and not state.run_dir:
            state.run_dir = tracer.run_dir
        if state.run_dir:
            path = tracer.save_image(state.step_count + 1, obs.screenshot_png)
            state.last_screenshot_path = path
            tracer.save_json(
                state.step_count + 1,
                "observation",
                {
                    "url": obs.url,
                    "title": obs.title,
                    "stage": state.stage,
                    "interaction_map_len": len(state.interaction_map),
                    "interaction_map": state.interaction_map,
                },
            )
        state.next_node = "decide"
        log_event(logger, "observe", url=obs.url, title=obs.title, stage=state.stage)
        return state.model_dump()

    def decide_node(state_dict: Dict[str, Any]) -> Dict[str, Any]:
        state = AgentState.model_validate(state_dict)
        if state.current_url:
            if "/releases" in state.current_url:
                state.stage = Stage.RELEASES
            elif "/search" in state.current_url:
                state.stage = Stage.SEARCH_RESULTS
            elif state.target_repo and state.target_repo.lower() in state.current_url.lower():
                state.stage = Stage.REPO
        if state.stage == Stage.RELEASES:
            state.next_node = "extract"
            return state.model_dump()
        subgoal = _subgoal_for_stage(state)
        raw = state.last_png_bytes_raw or b""
        if state.retry_count > 0:
            critique_goal = (
                subgoal
                + " The previous attempt did not change the URL. Return a corrected target using the interaction map."
            )
            interaction_map_json = _interaction_map_json(state.interaction_map)
            action = vision.get_action_hybrid(raw, interaction_map_json, critique_goal, state.stage.value)
        else:
            interaction_map_json = _interaction_map_json(state.interaction_map)
            action = vision.get_action_hybrid(raw, interaction_map_json, subgoal, state.stage.value)
        if action.type in ("click", "type") and not action.target:
            action = Action.model_validate(
                {
                    "type": "scroll",
                    "reason": "missing_target_scroll_down",
                    "scroll": {"direction": "down", "amount": 500},
                }
            )
        state.last_action = action.model_dump()
        if state.run_dir:
            tracer.save_json(state.step_count + 1, "action", state.last_action)
            if vision.last_request:
                tracer.save_json(state.step_count + 1, "vlm_request", vision.last_request)
            if vision.last_response_text:
                tracer.save_json(
                    state.step_count + 1,
                    "vlm_response_text",
                    {"text": vision.last_response_text},
                )
        state.next_node = "act"
        log_event(logger, "decide", subgoal=subgoal, action=state.last_action)
        return state.model_dump()

    def act_node(state_dict: Dict[str, Any]) -> Dict[str, Any]:
        state = AgentState.model_validate(state_dict)
        action = Action.model_validate(state.last_action or {"type": "noop", "reason": "missing"})
        _execute_action(browser, action, state)
        state.step_count += 1
        state.next_node = "validate"
        log_event(logger, "act", action=state.last_action, step=state.step_count)
        return state.model_dump()

    def validate_node(state_dict: Dict[str, Any]) -> Dict[str, Any]:
        state = AgentState.model_validate(state_dict)
        if not state.last_png_bytes:
            state.next_node = "observe"
            return state.model_dump()
        result, img_hash = validator.assess(state, state.last_png_bytes)
        log_event(logger, "validate", result=result.__dict__, hash=img_hash)

        expect = state.last_action.get("expect") if state.last_action else None
        if isinstance(expect, dict) and expect.get("page_contains_text"):
            expect_text = expect.get("page_contains_text")
            if not isinstance(expect_text, str) or len(expect_text) > 80:
                expect_text = None
            try:
                if expect_text:
                    browser.page.get_by_text(expect_text, exact=False).first.wait_for(state="visible", timeout=1200)
            except Exception:
                state.retry_count += 1
                if state.retry_count > state.max_retries_per_stage:
                    state.stage = Stage.DONE
                    state.next_node = END
                    return state.model_dump()
                state.next_node = "observe"
                return state.model_dump()

        if state.current_url and "/login" in state.current_url:
            state.next_node = "observe"
            return state.model_dump()

        if result.new_stage:
            state.stage = result.new_stage
            state.retry_count = 0
            state.refine_level = 0
            state.pending_candidates = []

        if result.should_stop:
            state.stage = Stage.DONE
            state.next_node = END
            return state.model_dump()

        if result.recovery_action:
            state.retry_count += 1
            if state.retry_count > state.max_retries_per_stage:
                state.stage = Stage.DONE
                state.next_node = END
                return state.model_dump()
            state.last_action = result.recovery_action
            state.next_node = "act"
            return state.model_dump()

        if (
            state.stage == Stage.HOME
            and state.current_url
            and "github.com" in state.current_url
            and state.last_action
            and state.last_action.get("type") == "type"
            and state.retry_count < state.max_retries_per_stage
        ):
            state.retry_count += 1
            state.last_action = {"type": "press", "reason": "home_search_shortcut", "key": "/"}
            state.next_node = "act"
            return state.model_dump()

        if (
            state.stage == Stage.SEARCH_RESULTS
            and state.last_action
            and state.last_action.get("type") == "click"
            and len(state.last_urls) >= 2
            and state.last_urls[-1] == state.last_urls[-2]
        ):
            state.refine_level = min(state.refine_level + 1, 2)
            state.retry_count += 1
            state.next_node = "observe"
            return state.model_dump()

        if result.should_extract:
            state.stage = Stage.RELEASES
            state.next_node = "extract"
            return state.model_dump()

        state.next_node = "observe"
        return state.model_dump()

    def extract_node(state_dict: Dict[str, Any]) -> Dict[str, Any]:
        state = AgentState.model_validate(state_dict)
        # Refresh on the latest release page and capture a full-page screenshot for extraction.
        try:
            if state.target_repo:
                latest_url = f"https://github.com/{state.target_repo}/releases/latest"
                if not state.current_url or "/releases/latest" not in state.current_url:
                    browser.page.goto(latest_url, wait_until="domcontentloaded")
            browser.wait_for_idle()
        except Exception:
            pass
        try:
            state.current_url = browser.page.url
            state.page_title = browser.page.title()
        except Exception:
            pass
        try:
            png = browser.page.screenshot(full_page=True)
        except Exception:
            png = None
        state.last_png_bytes = png
        state.last_png_bytes_raw = png
        if not state.last_png_bytes:
            state.next_node = "observe"
            return state.model_dump()
        release = extractor.extract(state.last_png_bytes, state.target_repo)
        state.extracted_release = release
        state.stage = Stage.EXTRACTED
        state.next_node = END
        log_event(logger, "extract", release=release.model_dump())
        return state.model_dump()

    graph.add_node("observe", observe_node)
    graph.add_node("decide", decide_node)
    graph.add_node("act", act_node)
    graph.add_node("validate", validate_node)
    graph.add_node("extract", extract_node)

    graph.set_entry_point("observe")
    graph.add_conditional_edges(
        "observe",
        lambda s: s.get("next_node", "decide"),
        {"decide": "decide"},
    )
    graph.add_conditional_edges(
        "decide",
        lambda s: s.get("next_node", "act"),
        {"act": "act", "extract": "extract"},
    )
    graph.add_conditional_edges(
        "act",
        lambda s: s.get("next_node", "validate"),
        {"validate": "validate"},
    )
    graph.add_conditional_edges(
        "validate",
        lambda s: s.get("next_node", "observe"),
        {"observe": "observe", "act": "act", "extract": "extract", END: END},
    )
    graph.add_conditional_edges(
        "extract",
        lambda s: s.get("next_node", END),
        {END: END},
    )

    return graph.compile()


def _subgoal_for_stage(state: AgentState) -> str:
    if state.stage == Stage.HOME:
        if _has_search_overlay(state.interaction_map) or _has_search_textbox(state.interaction_map):
            return (
                f"Type {state.target_repo} into the GitHub site search textbox shown in the interaction map, then press Enter. "
                "Use a textbox target (role='textbox') with name/label/placeholder 'Search' if available."
            )
        return (
            "Open the GitHub site search control so the search textbox appears. "
            "Click the header search button labeled 'Search or jump to...'."
        )
    if state.stage == Stage.SEARCH_RESULTS:
        return (
            "You are on GitHub search results. "
            f"Click the repository result for \"{state.target_repo}\". "
            "Prefer a link whose href contains the owner/repo."
        )
    if state.stage == Stage.REPO:
        if not _has_releases_link(state.interaction_map):
            return (
                "Scroll down to find the Releases section in the right sidebar. "
                "Then click the Releases link when it appears."
            )
        return (
            "Find and click the Releases section in the right sidebar. "
            "Prefer a link with href containing '/releases'. If not visible, scroll down until it appears."
        )
    if state.stage == Stage.RELEASES:
        return "Ensure the latest release card is visible and readable."
    return "Wait or noop."


def _execute_action(browser: BrowserSession, action: Action, state: AgentState) -> None:
    if action.type == "click" and action.target:
        ok = _click_target(browser, action)
        if not ok:
            if state.mode == "hybrid_dom" and state.stage == Stage.HOME:
                browser.press_key("/")
                browser.wait_for_idle()
                return
            state.retry_count += 1
            return
        if action.text and state.stage == Stage.HOME:
            browser.press_key("Meta+A")
            browser.press_key("Backspace")
            browser.type_text(action.text)
            browser.press_key("Enter")
        if action.key:
            browser.press_key(action.key)
        browser.wait_for_idle()
        return
    if action.type == "type":
        if action.target:
            # If model targeted a non-textbox, click it to open the textbox, then let next step type.
            if action.target.role and action.target.role != "textbox":
                _click_target(browser, Action.model_validate({**action.model_dump(), "type": "click"}))
                return
            ok = _fill_target(browser, action)
            if not ok:
                state.retry_count += 1
                return
        else:
            browser.type_text(action.text or "")
        if action.key:
            browser.press_key(action.key)
        elif action.text:
            browser.press_key("Enter")
        return
    if action.type == "press" and action.key:
        browser.press_key(action.key)
        browser.wait_for_idle()
        return
    if action.type == "scroll" and action.scroll:
        browser.scroll(action.scroll.direction, action.scroll.amount)
        return
    if action.type == "back":
        browser.back()
        return
    if action.type == "wait":
        browser.wait_for_idle()
        return
    # noop
    return


def _interaction_map_json(interaction_map: List[Dict[str, Any]]) -> str:
    try:
        import json
        return json.dumps(interaction_map, ensure_ascii=True, indent=2)
    except Exception:
        return "[]"


def _has_search_textbox(interaction_map: List[Dict[str, Any]]) -> bool:
    for item in interaction_map:
        if not isinstance(item, dict):
            continue
        if item.get("role") != "textbox":
            continue
        label = (item.get("aria_label") or "") + " " + (item.get("placeholder") or "") + " " + (item.get("label") or "")
        if "search" in label.lower():
            return True
    return False


def _has_search_overlay(interaction_map: List[Dict[str, Any]]) -> bool:
    for item in interaction_map:
        if not isinstance(item, dict):
            continue
        text = (item.get("text") or "") + " " + (item.get("aria_label") or "")
        if "search syntax tips" in text.lower():
            return True
        if "search all of github" in text.lower():
            return True
    return False


def _has_releases_link(interaction_map: List[Dict[str, Any]]) -> bool:
    for item in interaction_map:
        if not isinstance(item, dict):
            continue
        if item.get("role") != "link":
            continue
        href = (item.get("href") or "")
        text = (item.get("text") or "") + " " + (item.get("aria_label") or "")
        if "/releases" in href:
            return True
        if "releases" in text.lower():
            return True
    return False


def _locator_for_target(browser: BrowserSession, action: Action):
    target = action.target
    if not target:
        return None
    strategy = target.strategy
    nth = target.nth or 0
    page = browser.page
    if strategy in ("href_contains", "href") and target.href_contains:
        href = target.href_contains.replace("'", "\\'")
        locator = page.locator(f"a[href*='{href}']")
    elif strategy == "direct_selector" and target.selector:
        locator = page.locator(target.selector)
    elif strategy in ("role_name", "role+name") and target.role and target.name:
        locator = page.get_by_role(target.role, name=target.name, exact=False)
    elif strategy == "label" and target.label:
        locator = page.get_by_label(target.label, exact=False)
    elif strategy == "placeholder" and target.placeholder:
        locator = page.get_by_placeholder(target.placeholder)
    elif strategy == "text" and target.text:
        locator = page.get_by_text(target.text, exact=False)
    else:
        return None
    return locator.nth(nth)


def _click_target(browser: BrowserSession, action: Action) -> bool:
    locator = _locator_for_target(browser, action)
    if locator is None:
        return False
    if locator.count() == 0 or not _is_visible(locator):
        target = action.target
        if target and target.strategy in ("role_name", "role+name") and target.name:
            alt = browser.page.get_by_role("link", name=target.name, exact=False)
            if alt.count() > 0 and _is_visible(alt.nth(target.nth or 0)):
                locator = alt.nth(target.nth or 0)
            else:
                alt = browser.page.get_by_text(target.name, exact=False)
                if alt.count() > 0 and _is_visible(alt.nth(target.nth or 0)):
                    locator = alt.nth(target.nth or 0)
        if locator.count() == 0 or not _is_visible(locator):
            return False
    locator.wait_for(state="visible", timeout=2000)
    locator.click()
    return True


def _fill_target(browser: BrowserSession, action: Action) -> bool:
    locator = _locator_for_target(browser, action)
    if locator is None:
        return False
    if locator.count() == 0:
        return False
    locator.wait_for(state="visible", timeout=2000)
    locator.fill(action.text or "")
    return True


def _is_visible(locator) -> bool:
    try:
        return locator.is_visible()
    except Exception:
        return False
