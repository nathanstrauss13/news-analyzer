#!/usr/bin/env python3
"""Signal MCP server — a client-side adapter that plugs innate c3 audit data
into the client's own AI assistant.

DESIGN CONTRACT (do not weaken):
  * FACTS, NEVER CONCLUSIONS. Tools whitelist fields. Narrative payload
    fields (executive_summary, headline_move, per_llm_read, verdicts,
    rationales, gap_insights, partnership_play) are never returned. The
    interpretation layer is the consultative engagement, not this pipe.
  * EVERY response carries `convention` metadata: scope, counting method,
    denominators, so an assistant cannot mix grains silently.
  * NO tool returns a whole payload (0.7-1.3MB); everything is sliced here.
  * Per-client allowlist: only slugs in the config are reachable. No
    wildcards. (e.g. Xsight's config carries its branded slug ONLY.)
  * compare_runs recomputes BOTH runs from raw answers under ONE stated
    convention at query time — stored aggregates are era-dependent and are
    never diffed across runs.
  * READ-ONLY: no tool triggers data collection. request_rerun files a
    request for the operator; it never runs anything.

Config (env SIGNAL_MCP_CONFIG, default ~/.signal_mcp/config.json):
  { "base_url": "https://signal.innatec3.com",
    "client": "innate-internal",
    "audits": [ {"slug": "94f86163db", "label": "Campbell's pillar preview",
                 "run_date": "2026-08-25"}, ... ] }
"""
import json, os, re, ssl, sys, time, hashlib
from urllib.request import Request, urlopen

try:
    import certifi
    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:                       # pragma: no cover
    _SSL_CTX = ssl.create_default_context()

import threading

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    # Hosted mode: app.py imports this module on a box without the mcp SDK.
    # The shim preserves the decorator surface; only stdio serving needs the
    # real SDK (guarded in __main__).
    class MCPServer:  # type: ignore
        def __init__(self, name, instructions=None, **kw):
            self.name, self.instructions = name, instructions
        def tool(self, *a, **kw):
            return lambda fn: fn
        def run(self, *a, **kw):
            raise RuntimeError("mcp SDK not installed — stdio serving unavailable; "
                               "hosted dispatch uses TOOLS_REG instead")

# Config keys THIS build understands. _cfg() compares the config against
# these and injects a loud per-response warning for anything it cannot
# honor — an old process reading a newer config must say "I am ignoring
# evidence_mode" rather than silently serving incomplete output. (Born from
# two stale sessions agreeing on a wrong figure: correct config, correct
# data on disk, a confident answer built from neither, no signal.)
# Confidentiality keys (profiles) fail CLOSED instead — see _cfg().
KNOWN_TOP_KEYS = {"base_url", "client", "audits", "profiles"}
KNOWN_AUDIT_KEYS = {"slug", "label", "run_date", "evidence_file",
                    "evidence_mode", "classes_file", "qa_verified", "videos_file"}

CFG_PATH = os.environ.get("SIGNAL_MCP_CONFIG",
                          os.path.expanduser("~/.signal_mcp/config.json"))
CACHE_TTL = int(os.environ.get("SIGNAL_MCP_CACHE_TTL", 24 * 3600))
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))


def _writable_dir(preferred, fallback):
    try:
        os.makedirs(preferred, exist_ok=True)
        return preferred
    except Exception:
        os.makedirs(fallback, exist_ok=True)
        return fallback


CACHE_DIR = _writable_dir(os.path.expanduser("~/.signal_mcp/cache"),
                          "/tmp/signal_mcp_cache")
REQUESTS_LOG = os.path.join(_writable_dir(os.path.expanduser("~/.signal_mcp"),
                                          "/tmp/signal_mcp"), "rerun_requests.log")

# Hosted mode: a per-request config override (set by the HTTP dispatcher after
# key->profile resolution) that takes precedence over the config file. Thread-
# local so concurrent requests for different clients can never see each
# other's allowlists.
_CFG_LOCAL = threading.local()


def _resolve_path(p):
    """Supplement paths: ~ expands; relative paths resolve against this
    module's directory (so repo-shipped data/ files work on any host)."""
    p = os.path.expanduser(p or "")
    return p if os.path.isabs(p) else os.path.join(_MODULE_DIR, p)

SERVER_INSTRUCTIONS = (
    "Every response's convention block carries server_build (the code this "
    "server process loaded) and, when determinable, a stale_server warning. "
    "If stale_server or config_features_unsupported is present, or build_check is unavailable, or "
    "server_build differs from a build named elsewhere in the conversation, "
    "SAY SO before reporting any figure — the numbers may come from "
    "outdated logic, or their currency could not be confirmed.")

server = MCPServer(
    "signal-audit",
    instructions=SERVER_INSTRUCTIONS)


# Build stamp, computed at process start from the code actually loaded. Every
# response carries it, so a stale server process is self-identifying: two
# teammates comparing outputs see differing stamps before they argue about
# numbers. (Born from a real incident: a bug report filed against a fix that
# had shipped hours earlier, invisible because the reporting process predated
# the commit and nothing in its output said so.)
def _build_stamp():
    h = hashlib.sha256()
    here = os.path.dirname(os.path.abspath(__file__))
    for fn in ("signal_mcp.py", "conventions.py"):
        try:
            h.update(open(os.path.join(here, fn), "rb").read())
        except Exception:
            pass
    return h.hexdigest()[:12]

SERVER_BUILD = _build_stamp()
_STALE = {"checked": False, "warning": None, "status": None}


def _build_state():
    """Self-DETECTING staleness with an explicit tri-state — verified /
    stale / unavailable. Unknown is never rendered as silence: when the
    reference cannot be fetched the response says "could not confirm"
    rather than saying nothing (unknown != assumed-fine — the same
    distinction never_fetched preserves for page checks). Fail-open:
    serving never blocks on the check. Returns (status, warning_or_None)."""
    if not _STALE["checked"]:
        _STALE["checked"] = True
        try:
            cfg = _cfg()
            url = f"{cfg['base_url']}/mcp/current-build"
            ref = json.loads(urlopen(Request(url, headers={"User-Agent": "signal-mcp/1.0"}),
                                     timeout=10, context=_SSL_CTX).read().decode())
            cur = ref.get("current_build")
            if not cur:
                _STALE["status"] = "unavailable — could not confirm this server is current"
            elif cur != SERVER_BUILD:
                _STALE["status"] = "stale"
                _STALE["warning"] = (
                    f"STALE SERVER: this process loaded build {SERVER_BUILD} but the "
                    f"current build is {cur}. Restart the assistant's connection before "
                    f"relying on any figure — reporting logic may have changed.")
            else:
                _STALE["status"] = "verified current"
        except Exception:
            _STALE["status"] = "unavailable — could not confirm this server is current"
    return _STALE["status"], _STALE["warning"]

# ── config / fetch / cache ────────────────────────────────────────────────

def _cfg():
    """Load config. Two shapes:

    Flat (single-context use, e.g. internal dogfood):
        {"audits": [{"slug": ...}, ...]}

    Profiled (REQUIRED once audits for more than one client/prospect exist):
        {"profiles": {"acme-demo": {"audits": [...]}, ...}}
        + env SIGNAL_MCP_PROFILE naming the active profile.

    FAIL-CLOSED RULE: when profiles exist and no profile is selected, every
    tool errors instead of enumerating. A config that accumulates prospect
    audits must never disclose one prospect's presence to another via a
    careless list_audits — the obvious call fails safe rather than leaking
    the pipeline. Selection is explicit, per server registration, never a
    default."""
    override = getattr(_CFG_LOCAL, "cfg", None)
    if override is not None:
        c = dict(override)
        c.setdefault("base_url", "https://signal.innatec3.com")
        c["_by_slug"] = {a["slug"]: a for a in c.get("audits", [])}
        unknown = set()
        for a in c.get("audits", []):
            unknown |= set(a) - KNOWN_AUDIT_KEYS
        c["_unsupported"] = sorted(unknown)
        return c
    with open(CFG_PATH) as f:
        c = json.load(f)
    c.setdefault("base_url", "https://signal.innatec3.com")
    profiles = c.get("profiles")
    if profiles:
        name = os.environ.get("SIGNAL_MCP_PROFILE", "")
        if not name or name not in profiles:
            raise ValueError(
                "This config holds multiple client/prospect profiles and no active "
                "profile is selected. Set SIGNAL_MCP_PROFILE in the server "
                "registration to exactly one profile name. Refusing to enumerate "
                "or serve audits without an explicit selection — the audit list "
                "itself is confidential across profiles.")
        prof = profiles[name]
        c["audits"] = prof.get("audits", [])
        c["client"] = prof.get("client", name)
    c["_by_slug"] = {a["slug"]: a for a in c.get("audits", [])}
    unknown = {k for k in c if not k.startswith("_")} - KNOWN_TOP_KEYS - {"client"}
    for a in c.get("audits", []):
        unknown |= set(a) - KNOWN_AUDIT_KEYS
    c["_unsupported"] = sorted(unknown)
    return c


def _payload(slug):
    cfg = _cfg()
    if slug not in cfg["_by_slug"]:
        raise ValueError(f"slug '{slug}' is not in this client's audit list — "
                         f"use list_audits for the slugs available to you")
    fp = os.path.join(CACHE_DIR, hashlib.sha1(slug.encode()).hexdigest() + ".json")
    if os.path.exists(fp) and time.time() - os.path.getmtime(fp) < CACHE_TTL:
        with open(fp) as f:
            return json.load(f)
    url = f"{cfg['base_url']}/signal/{slug}.json"
    req = Request(url, headers={"User-Agent": "signal-mcp/1.0"})
    raw = urlopen(req, timeout=60, context=_SSL_CTX).read().decode("utf-8")
    try:
        data = json.loads(raw)
    except ValueError:
        # The route redirects to the app's front page (HTML) when no payload
        # is hosted under the slug; say that rather than "parse error".
        raise ValueError(f"audit '{slug}' is listed for this client but no data payload is hosted "
                         f"at {url} yet; the operator has to publish it (the findings board, if any, "
                         f"is unaffected)")
    if not isinstance(data, dict) or not data.get("all_responses"):
        raise ValueError(f"audit '{slug}' is hosted but carries no answers")
    with open(fp, "w") as f:
        json.dump(data, f)
    return data


# ── conventions (mirrors the platform's read-time rules) ──────────────────

from conventions import (URLISH_RE, GENERIC_TOKENS as _GENERIC_TOKENS,
                         root_of as _root, forms_to_pattern as _forms_to_pattern,
                         type_of as _type_of, split_rows as _split_rows)


def _convention(payload, counting="stored (full-text: name anywhere in the answer, cited links included)"):
    _, unb, branded = _split_rows(payload)
    _bstat, _bwarn = _build_state()
    _unsup = _cfg().get("_unsupported") or []
    return {
        "server_build": SERVER_BUILD,
        "build_check": _bstat,
        **({"config_features_unsupported":
            f"this server build does not understand config keys {_unsup} — output "
            f"may be incomplete; restart or update the connector before relying on "
            f"figures"} if _unsup else {}),
        **({"stale_server": _bwarn} if _bwarn else {}),
        "scope": payload.get("metrics_scope") or "all_responses",
        "counting": counting,
        "denominators": {"all_answers": len(payload.get("all_responses") or []),
                         "unbranded_answers": len(unb),
                         "branded_answers": (len(payload.get("all_responses") or []) - len(unb))},
        "note": ("Landscape/presence metrics are computed on unbranded answers only; "
                 "branded prompts name the brand by construction. Counts of citations "
                 "and counts of answers are different units — each figure is labeled."),
    }


def _build_block():
    """Build/staleness fields alone, for responses that span audits (or carry
    no figures) and so have no single payload to derive scope from."""
    _bstat, _bwarn = _build_state()
    _unsup = _cfg().get("_unsupported") or []
    return {
        "server_build": SERVER_BUILD,
        "build_check": _bstat,
        **({"config_features_unsupported":
            f"this server build does not understand config keys {_unsup} — output "
            f"may be incomplete; restart or update the connector before relying on "
            f"figures"} if _unsup else {}),
        **({"stale_server": _bwarn} if _bwarn else {}),
    }


def _evidence(slug, payload):
    """Page-level evidence for a slug: the payload's own citation_checks
    when present, else a config-declared supplement file (an offline
    full-corpus grounding pass, run after collection — e.g. for frozen
    public payloads that predate in-run page checks). Returns
    (checks_dict, source_note). Supplement entries carry checked_date."""
    cc = dict(payload.get("citation_checks") or {})
    meta = _cfg()["_by_slug"].get(slug, {})
    ef = meta.get("evidence_file")
    if ef and os.path.exists(_resolve_path(ef)):
        with open(_resolve_path(ef)) as f:
            sup = json.load(f)
        sup_cc = {k: v for k, v in sup.items() if not k.startswith("_")}
        mode = meta.get("evidence_mode", "extend")
        if mode == "replace" and sup_cc:
            # A full-corpus single-epoch pass REPLACES mixed-epoch run-time
            # checks: one fetch date, one method, one definition of
            # "readable" — so every surface (MCP, export bundle, workbook)
            # reports the identical split. "extend" (default) keeps run-time
            # values and fills gaps, which mixes epochs; use it only when the
            # supplement is partial.
            return sup_cc, (sup.get("_note") or "offline full-corpus pass") +                 " [replaces run-time checks: single fetch epoch]"
        added = 0
        for k, v in sup_cc.items():
            if k not in cc:
                cc[k] = v
                added += 1
        if cc and added:
            note = (f"run-time checks extended by an offline full-corpus pass "
                    f"(+{added} URLs; {sup.get('_note') or 'offline pass'})")
            return cc, note
        if not payload.get("citation_checks") and cc:
            return cc, sup.get("_note") or "offline full-corpus grounding pass"
    if cc:
        return cc, "collected at run time (top-cited subset)"
    return {}, "no page-level evidence available for this audit"


def _classes(slug, payload):
    """Domain-root -> source_type map. From the payload's own domain_types
    when present, else a config-declared classes_file supplement (an offline
    full-coverage pass with the platform's classifier — one classifier, one
    taxonomy). Returns (map, source_note)."""
    dt = dict(payload.get("domain_types") or {})
    meta = _cfg()["_by_slug"].get(slug, {})
    cf = meta.get("classes_file")
    if cf and os.path.exists(_resolve_path(cf)):
        with open(_resolve_path(cf)) as f:
            sup = json.load(f)
        sup_cc = {k: v for k, v in sup.items() if not k.startswith("_")}
        if dt:
            # MERGE, same lesson as _evidence and missed here first: native
            # run-time classes win on their roots; the supplement fills the
            # remaining roots and contributes host-grain entries (host-first
            # lookup makes those override root classes where a subdomain
            # carries citations). Returning natives alone silently classified
            # only the top-cited roots and halved the editorial rollup.
            merged = dict(sup_cc)
            merged.update(dt)
            return merged, ("payload-native domain_types + offline supplement "
                            "(one classifier; host-first, root fallback)")
        return sup_cc, sup.get("_note") or "offline classification pass"
    if dt:
        return dt, "classified at run time"
    return {}, "no source classification available for this audit"


def _label(slug, payload):
    meta = _cfg()["_by_slug"].get(slug, {})
    return {"slug": slug, "brand": payload.get("brand"),
            "label": meta.get("label"), "run_date": meta.get("run_date")}


VERBATIM_NOTE = ("Verbatim AI-agent output collected during the audit. Claims in the text "
                 "are the agent's, not innate c3's; citations are as the agent gave them.")


# ── tools ─────────────────────────────────────────────────────────────────

@server.tool()
def list_audits() -> dict:
    """List the audits available to this client: slug, brand, label, run date,
    answer counts. Facts only; use the slug with the other tools."""
    out = []
    for a in _cfg().get("audits", []):
        try:
            p = _payload(a["slug"])
            rows, unb, _ = _split_rows(p)
            out.append({**_label(a["slug"], p),
                        "answers": len(rows), "unbranded_answers": len(unb),
                        "agents": sorted({r.get("llm") for r in rows if r.get("llm")}),
                        # The flag lives on the payload (set at upload) or on the
                        # audit's profile entry (set in code after a PD QA pass).
                        "qa_verified": bool(p.get("qa_verified") or a.get("qa_verified"))})
        except Exception as e:
            out.append({"slug": a.get("slug"), "error": str(e)[:120]})
    return {"audits": out, "convention": _build_block()}


@server.tool()
def get_audit(slug: str) -> dict:
    """Headline facts for one audit, from the platform's stored, QA-gated
    numbers: brand presence (with the named-in-prose vs cited-in-links-only
    split), per-agent visibility, prompt counts, citation totals, and the
    page-fetch ratio. Numbers come with denominators; no interpretation."""
    p = _payload(slug)
    rows, unb, branded = _split_rows(p)
    cc, ev_note = _evidence(slug, p)
    def _urls(rr):
        return {c.get("url") for r in rr for c in (r.get("citations") or [])
                if isinstance(c, dict) and c.get("url")}
    urls, urls_unb = _urls(rows), _urls(unb)
    loaded = sum(1 for v in cc.values() if v.get("status") == "ok")
    # search_grounded is a measurement only when the rows carry a per-answer
    # grounded flag. Payloads collected without one (e.g. the August 2026
    # Xsight baseline) get the platform's static per-agent default at upload;
    # report null for those rather than an assumption dressed as a reading.
    _has_flag = any("grounded" in r for r in rows)
    per_llm = [{"agent": x.get("llm"),
                "answers_mentioning_brand": x.get("mentions"),
                "of_answers": x.get("total"),
                "named_in_prose": x.get("named_prose"),
                "search_grounded": x.get("grounded") if _has_flag else None}
               for x in (p.get("per_llm_visibility") or [])]
    return {
        **_label(slug, p),
        "category": p.get("category"),
        "prompts": {"branded": len(branded),
                    "unbranded": len((p.get("prompt_sets") or {}).get("unbranded") or [])},
        "brand_presence": {
            "answers_mentioning_brand": p.get("brand_mention_count"),
            "of_unbranded_answers": len(unb),
            "split": p.get("brand_presence_split"),
            "split_definitions": {
                "named_prose": "the brand name appears in the answer text itself",
                "cited_only": "the name appears only inside cited link URLs — a reader "
                              "sees it only if they open the links"}},
        "per_agent": per_llm,
        **({} if _has_flag else {"per_agent_note": "search_grounded is null: this run recorded no "
                                 "per-answer grounded flag, so grounding was not measured"}),
        "citations": {
            "extracted_unbranded_scope": p.get("total_citations_extracted"),
            "distinct_urls_all_answers": len(urls),
            "distinct_urls_unbranded_answers": len(urls_unb),
            "scope_note": "extracted_unbranded_scope counts citations in unbranded answers "
                          "only (the platform's stored metric); the distinct-URL figures are "
                          "labeled by scope — never compare counts across different scopes"},
        "page_fetch_ratio": {"scope": "all answers (branded + unbranded) — page checks cover "
                             "the full citation set",
                             "distinct_cited_urls": len(urls), "fetched": len(cc),
                             "loaded": loaded, "bot_walled": len(cc) - loaded,
                             "never_fetched": max(0, len(urls) - len(cc)),
                             "evidence_source": ev_note,
                             "note": "Page-level evidence exists only for the fetched subset."},
        "convention": _convention(p),
    }


_BRAND_IN_ANSWER = ("", "named", "named_prose", "named_first", "absent")


def _answer_brand_state(payload, pat, comp_pats):
    """Classify every answer row by how the brand appears in it, under the
    compare_runs convention: 'named_prose' = the brand pattern matches the
    answer text with URLs stripped; 'cited_links_only' = it matches only
    inside cited link URLs; 'absent' = no match. 'named_first' additionally
    requires the brand's first prose mention to precede every competitor's
    first prose mention (competitors from the payload's own list). Returns
    {(agent, prompt): {"state", "named_first"}}."""
    out = {}
    for r in payload.get("all_responses") or []:
        t = r.get("response") or ""
        prose = URLISH_RE.sub(" ", t)
        m = pat.search(prose)
        if m:
            state = "named_prose"
            first = min((cm.start() for cp in comp_pats for cm in [cp.search(prose)] if cm),
                        default=None)
            named_first = first is None or m.start() < first
        elif pat.search(t):
            state, named_first = "cited_links_only", False
        else:
            state, named_first = "absent", False
        out[(r.get("llm"), r.get("prompt"))] = {"state": state, "named_first": named_first}
    return out


def _brand_patterns(payload):
    forms = [payload.get("brand") or ""] + [a for a in (payload.get("brand_aliases") or [])
                                            if isinstance(a, str)]
    comps = []
    for c in payload.get("competitors") or []:
        name = c.get("name") if isinstance(c, dict) else c
        if isinstance(name, str) and name.strip():
            # exact form only: the brand pattern's first-token expansion would
            # turn "General Mills" into a match on every "general"
            comps.append(re.compile(r"\b" + re.escape(name.strip()).replace(r"\'", "'?")
                                    + r"(?:'?s)?\b", re.I))
    return _forms_to_pattern(forms), comps


def _owned_roots(payload):
    return {_root(d) for d in (payload.get("brand_domains") or []) if isinstance(d, str) and d}


def _source_type_of(url, root, cls_map, owned_roots):
    """Classified type of a cited URL, with the audit's own domains reported
    as 'owned' (the run-time class map leaves brand domains unlabelled)."""
    if root in owned_roots:
        return "owned"
    return _type_of(url, cls_map) or cls_map.get(root)


@server.tool()
def query_citations(slug: str, domain: str = "", agent: str = "",
                    prompt_contains: str = "", limit: int = 40,
                    prompt_class: str = "", brand_in_answer: str = "",
                    source_type: str = "", url_contains: str = "",
                    group_by: str = "") -> dict:
    """Citations from one audit, filterable by domain root, agent, prompt
    substring, prompt_class ('branded' | 'unbranded'), brand_in_answer
    ('named' = brand appears anywhere in the answer incl. link URLs;
    'named_prose' = in the answer text itself; 'named_first' = named in prose
    before any competitor; 'absent'), source_type (the classified type of the
    cited domain, e.g. editorial, corporate, competitor; 'owned' = the
    audited brand's own domains) and url_contains
    (case-insensitive substring of the cited URL). Returns citation rows
    (prompt, agent, url, domain root, source type, brand state of the answer)
    plus totals with denominators. group_by='domain' returns instead a
    ranked table over the FULL matching set (citations and distinct answers
    per domain root, top `limit`), so 'most cited' questions are never
    truncated by the row cap. A domain cited 12 times may appear in fewer
    answers — both units are reported."""
    p = _payload(slug)
    rows, unb, branded = _split_rows(p)
    _cls_map, _cls_note = _classes(slug, p)
    if brand_in_answer not in _BRAND_IN_ANSWER:
        raise ValueError(f"brand_in_answer must be one of {[x for x in _BRAND_IN_ANSWER if x]}")
    if prompt_class not in ("", "branded", "unbranded"):
        raise ValueError("prompt_class must be 'branded' or 'unbranded'")
    if group_by not in ("", "domain"):
        raise ValueError("group_by supports only 'domain'")
    states = None
    if brand_in_answer:
        pat, comp_pats = _brand_patterns(p)
        states = _answer_brand_state(p, pat, comp_pats)
    owned = _owned_roots(p)
    hits, answers_with = [], set()
    groups = {}
    total = matched = 0
    for r in rows:
        key = (r.get("llm"), r.get("prompt"))
        pclass = "branded" if r.get("prompt") in branded else "unbranded"
        st = states.get(key) if states is not None else None
        for c in (r.get("citations") or []):
            if not isinstance(c, dict) or not c.get("url"):
                continue
            root = _root(c.get("domain") or c["url"].split("//")[-1])
            total += 1
            if domain and _root(domain) != root:
                continue
            if agent and r.get("llm", "").lower() != agent.lower():
                continue
            if prompt_contains and prompt_contains.lower() not in r.get("prompt", "").lower():
                continue
            if prompt_class and pclass != prompt_class:
                continue
            if url_contains and url_contains.lower() not in c["url"].lower():
                continue
            stype = _source_type_of(c["url"], root, _cls_map, owned)
            if source_type and (stype or "unclassified").lower() != source_type.lower():
                continue
            if st is not None:
                if brand_in_answer == "named" and st["state"] == "absent":
                    continue
                if brand_in_answer == "named_prose" and st["state"] != "named_prose":
                    continue
                if brand_in_answer == "named_first" and not st["named_first"]:
                    continue
                if brand_in_answer == "absent" and st["state"] != "absent":
                    continue
            matched += 1
            answers_with.add(key)
            g = groups.setdefault(root, {"domain_root": root, "source_type": stype,
                                         "citations": 0, "answers": set()})
            g["citations"] += 1
            g["answers"].add(key)
            if group_by != "domain" and len(hits) < max(1, min(limit, 100)):
                hits.append({"prompt": r.get("prompt"), "prompt_class": pclass,
                             "agent": r.get("llm"), "url": c["url"], "domain_root": root,
                             "source_type": stype,
                             **({"brand_in_answer": st["state"],
                                 "brand_named_first": st["named_first"]} if st else {})})
    out = {**_label(slug, p),
           "filter": {"domain": domain or None, "agent": agent or None,
                      "prompt_contains": prompt_contains or None,
                      "prompt_class": prompt_class or None,
                      "brand_in_answer": brand_in_answer or None,
                      "source_type": source_type or None,
                      "url_contains": url_contains or None},
           "matching_citations": matched,
           "answers_containing_matches": len(answers_with),
           "of_total_citations_all_answers": total,
           "scope_note": "this tool searches ALL answers (branded + unbranded) unless "
                         "prompt_class is set; each row carries prompt_class so results can "
                         "be filtered to one scope",
           "brand_in_answer_definitions": {
               "named": "the brand pattern (name + aliases) matches anywhere in the answer, "
                        "cited link URLs included",
               "named_prose": "matches the answer text with URLs stripped",
               "named_first": "named_prose, and the brand's first mention precedes every "
                              "competitor's first mention (competitors = the audit's own list)",
               "absent": "no match anywhere in the answer"} if brand_in_answer else None,
           "source_type_source": _cls_note,
           "convention": _convention(p)}
    if group_by == "domain":
        table = sorted(groups.values(), key=lambda g: (-g["citations"], -len(g["answers"]),
                                                       g["domain_root"]))
        out["domains"] = [{"domain_root": g["domain_root"], "source_type": g["source_type"],
                           "citations": g["citations"], "answers_citing": len(g["answers"])}
                          for g in table[:max(1, min(limit, 200))]]
        out["domains_scope"] = (f"top {min(max(1, min(limit, 200)), len(table))} of {len(table)} "
                                "domain roots in the matching set, ranked by citations then "
                                "answers; counts cover the FULL matching set, not a row slice")
    else:
        out["citations_returned"] = hits
        out["rows_scope"] = (f"first {len(hits)} of {matched} matching citations — do not "
                             "aggregate from this slice; use group_by='domain' or the totals")
    return out


@server.tool()
def outlet_profile(slug: str, domain: str) -> dict:
    """One outlet/domain in one audit: citation count, answers citing it,
    which agents cite it, share-of-voice numbers (with denominators), and
    page-level evidence for its fetched URLs. Facts only — no verdicts."""
    p = _payload(slug)
    rows, unb, _ = _split_rows(p)
    root = _root(domain)
    _, unb_, branded_ = _split_rows(p)
    cites, cites_unb, answers, agents = 0, 0, set(), set()
    for r in rows:
        for c in (r.get("citations") or []):
            if isinstance(c, dict) and _root(c.get("domain") or c.get("url", "")) == root:
                cites += 1
                if r.get("prompt") not in branded_:
                    cites_unb += 1
                answers.add((r.get("llm"), r.get("prompt")))
                agents.add(r.get("llm"))
    sov = next((o for o in (p.get("outlet_sov") or []) if _root(o.get("domain", "")) == root), None)
    # The stored SoV metric is defined on unbranded answers. An audit with no
    # unbranded questions has no such scope, so the block is withheld rather
    # than shown under a label it does not meet.
    sov_withheld = bool(sov) and not unb
    if sov_withheld:
        sov = None
    sov_facts = None
    if sov:
        sov_facts = {k: sov.get(k) for k in
                     ("responses_citing", "brand_mentions_at_outlet", "brand_sov_at_outlet",
                      "brand_overall_sov", "brand_sov_differential") if k in sov}
        comp = sov.get("all_competitors_at_outlet") or []
        sov_facts["competitors_at_outlet"] = [
            {k: c.get(k) for k in ("name", "mentions_at_outlet", "sov_at_outlet", "overall_sov")}
            for c in comp[:6]]
    cc, ev_note = _evidence(slug, p)
    pages = [{"url": u, "fetch_status": v.get("status"),
              "brand_mentions_on_page": v.get("brand_count"),
              "page_title": (v.get("title") or "")[:120],
              **({"checked_date": v["checked_date"]} if v.get("checked_date") else {}),
              **({"fetch_note": v["note"]} if v.get("note") else {})}
             for u, v in cc.items() if _root(u.split("//")[-1]) == root]
    _cls_map, _cls_note = _classes(slug, p)
    return {**_label(slug, p), "domain_root": root,
            "source_type": _cls_map.get(root),
            "source_type_source": _cls_note,
            "citations_all_answers": cites,
            "citations_unbranded_answers": cites_unb,
            "answers_citing_all_scopes": len(answers),
            "agents_citing": sorted(a for a in agents if a),
            "share_of_voice": sov_facts,
            "share_of_voice_scope": "unbranded answers only (the platform's stored SoV "
                                    "metric) — compare it with citations_unbranded_answers, "
                                    "never with the all-answers count" if sov_facts else (
                                        "not applicable: this audit has no unbranded questions, "
                                        "so share of voice is not reported" if sov_withheld else None),
            "page_evidence": pages[:20],
            "page_evidence_source": ev_note,
            "convention": _convention(p)}


@server.tool()
def get_responses(slug: str, prompt_contains: str = "", agent: str = "",
                  max_chars: int = 4000) -> dict:
    """Verbatim agent answers from one audit, filtered by prompt substring
    and/or agent. NOTE: this is raw AI-agent output — the claims are the
    agent's, not innate c3's. Long answers are truncated to max_chars with
    the full length stated."""
    p = _payload(slug)
    rows, _, branded = _split_rows(p)
    out = []
    for r in rows:
        if prompt_contains and prompt_contains.lower() not in r.get("prompt", "").lower():
            continue
        if agent and r.get("llm", "").lower() != agent.lower():
            continue
        t = r.get("response") or ""
        out.append({"prompt": r.get("prompt"),
                    "prompt_class": "branded" if r.get("prompt") in branded else "unbranded",
                    "agent": r.get("llm"), "search_grounded": r.get("grounded"),
                    "response_chars": len(t),
                    "response": t[:max(500, min(max_chars, 12000))],
                    "truncated": len(t) > max_chars,
                    "citations": [c.get("url") for c in (r.get("citations") or [])
                                  if isinstance(c, dict)][:15]})
        if len(out) >= 10:
            break
    return {**_label(slug, p), "note": VERBATIM_NOTE,
            "answers_returned": len(out), "answers": out,
            "convention": _convention(p)}


@server.tool()
def get_page_evidence(slug: str, only_missing_brand: bool = False, limit: int = 50,
                      offset: int = 0, url_contains: str = "", title_contains: str = "",
                      source_type: str = "", sort: str = "") -> dict:
    """Page-level grounding for one audit: for each fetched cited URL, whether
    it loaded, how many times the brand appears ON THE PAGE (as opposed to in
    the AI's answer), its page title, and how often the audit's answers cited
    it (times_cited, answers_citing). Filters: url_contains and
    title_contains (case-insensitive substrings), source_type, and
    only_missing_brand (loaded pages that never name the brand). Page through
    the full set with offset + limit; sort='times_cited' ranks pages by how
    often they were cited. The fetch ratio states coverage plainly — this
    evidence exists only for the fetched subset, never the whole citation set."""
    p = _payload(slug)
    rows, _, _ = _split_rows(p)
    cc, ev_note = _evidence(slug, p)
    urls = {c.get("url") for r in rows for c in (r.get("citations") or [])
            if isinstance(c, dict) and c.get("url")}
    cited, cited_answers = {}, {}
    for r in rows:
        for c in (r.get("citations") or []):
            if isinstance(c, dict) and c.get("url"):
                cited[c["url"]] = cited.get(c["url"], 0) + 1
                cited_answers.setdefault(c["url"], set()).add((r.get("llm"), r.get("prompt")))
    if sort not in ("", "times_cited"):
        raise ValueError("sort supports only 'times_cited'")
    loaded = [(u, v) for u, v in cc.items() if v.get("status") == "ok"]
    silent = [u for u, v in loaded if not v.get("brand_count")]
    _cls_map, _cls_note = _classes(slug, p)
    _owned = _owned_roots(p)
    # Full-set outlet rollup (never limited by `limit`): the story unit is the
    # OUTLET; pages are the evidence underneath. An outlet counts as
    # never_mentioning only when NONE of its loaded pages mentions the brand.
    _out = {}
    for u, v in cc.items():
        if v.get("status") != "ok":
            continue
        # Outlet unit = registrable ROOT (buyer-reproducible: filtering the
        # shipped per-URL table by source_type and counting distinct
        # domain_root reproduces these figures exactly). Classification of
        # each PAGE stays host-first; the outlet key does not split on host.
        key = _root(u.split("//")[-1])
        t = _source_type_of(u, key, _cls_map, _owned) or "unclassified"
        d = _out.setdefault((t, key), [0, 0])
        d[0] += 1
        if v.get("brand_count"):
            d[1] += 1
    rollup = {}
    for (t, key), (n_pages, n_ment) in _out.items():
        r = rollup.setdefault(t, {"outlets_with_loaded_pages": 0,
                                  "outlets_never_mentioning_brand": 0,
                                  "pages_loaded": 0, "pages_mentioning_brand": 0})
        r["outlets_with_loaded_pages"] += 1
        r["pages_loaded"] += n_pages
        r["pages_mentioning_brand"] += n_ment
        if n_ment == 0:
            r["outlets_never_mentioning_brand"] += 1
    items = [{"url": u, "fetch_status": v.get("status"),
              "brand_mentions_on_page": v.get("brand_count") or 0,
              "page_title": (v.get("title") or "")[:120],
              "source_type": _source_type_of(u, _root(u.split("//")[-1]), _cls_map, _owned),
              "times_cited": cited.get(u, 0),
              "answers_citing": len(cited_answers.get(u, ())),
              **({"checked_date": v["checked_date"]} if v.get("checked_date") else {}),
              **({"fetch_note": v["note"]} if v.get("note") else {})}
             for u, v in cc.items()
             if not (only_missing_brand and (v.get("status") != "ok" or v.get("brand_count")))
             and (not url_contains or url_contains.lower() in u.lower())
             and (not title_contains or title_contains.lower() in (v.get("title") or "").lower())
             and (not source_type or
                  (_source_type_of(u, _root(u.split("//")[-1]), _cls_map, _owned)
                   or "unclassified").lower() == source_type.lower())]
    if sort == "times_cited":
        items.sort(key=lambda x: (-x["times_cited"], -x["answers_citing"], x["url"]))
    lim = max(1, min(limit, 100))
    off = max(0, offset)
    page = items[off:off + lim]
    return {**_label(slug, p),
            "filter": {"only_missing_brand": only_missing_brand or None,
                       "url_contains": url_contains or None,
                       "title_contains": title_contains or None,
                       "source_type": source_type or None, "sort": sort or None},
            "matching_pages": len(items),
            "fetch_ratio": {"scope": "all answers (branded + unbranded)",
                            "distinct_cited_urls": len(urls), "fetched": len(cc),
                            "loaded": len(loaded), "bot_walled": len(cc) - len(loaded),
                            "never_fetched": max(0, len(urls) - len(cc))},
            "loaded_pages_not_mentioning_brand": len(silent),
            "of_loaded_pages": len(loaded),
            "outlet_rollup_by_type": rollup,
            "rollup_scope": "FULL evidence set (never limited by `limit`); classification is "
                            "host-first with root fallback; an outlet is 'never mentioning' "
                            "only if none of its loaded pages mentions the brand",
            "evidence_source": ev_note,
            "source_type_source": _cls_note,
            **({"youtube_note": "YouTube pages are bot-walled in this page pass, so their rows "
                                "carry titles only. The cited videos' transcripts were read "
                                "separately: use get_video_transcripts for which houses each "
                                "creator names."}
               if _cfg()["_by_slug"].get(slug, {}).get("videos_file") else {}),
            "pages": page,
            "pages_scope": f"rows {off + 1}-{off + len(page)} of {len(items)} matching evidence "
                           "rows (page with offset) — do NOT aggregate from this slice; use "
                           "outlet_rollup_by_type and the fetch/loaded totals above, which "
                           "cover the full set",
            "next_offset": off + lim if off + lim < len(items) else None,
            "convention": _convention(p)}


_VID_RE = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})")


@server.tool()
def get_video_transcripts(slug: str, house: str = "", channel_contains: str = "",
                          only_read: bool = False, limit: int = 25, offset: int = 0) -> dict:
    """YouTube videos cited in the audit's answers to unbranded questions, with
    what each video's transcript says: which fragrance houses the creator
    names (name matches per house), how often the audit's answers cite the
    video, and up to three short excerpts where the creator names the audited
    brand. `house_rollup` counts the read videos naming each house, over the
    full set. Filters: house (videos naming that house; adds co_named_rollup,
    the other houses those same videos name), channel_contains, only_read.
    Use this tool, never get_page_evidence, for what YouTube creators say:
    the page pass could not load YouTube. A transcript counts as read above a minimum length; the
    coverage block states how many cited videos were read. Transcripts are
    auto-generated captions, so names are matched with their common
    misspellings. Facts only: a name match says the creator named the house,
    never whether the creator recommends it."""
    p = _payload(slug)
    meta = _cfg()["_by_slug"].get(slug, {})
    vf = meta.get("videos_file")
    if not vf or not os.path.exists(_resolve_path(vf)):
        raise ValueError(f"no video transcript data is available for audit '{slug}'")
    with open(_resolve_path(vf)) as f:
        doc = json.load(f)
    vids = doc.get("videos") or {}
    _, unb, _ = _split_rows(p)
    cites, answers, agents = {}, {}, {}
    for r in unb:
        for c in (r.get("citations") or []):
            u = c.get("url") if isinstance(c, dict) else None
            m = _VID_RE.search(u) if u and "youtu" in u else None
            if not m:
                continue
            v = m.group(1)
            cites[v] = cites.get(v, 0) + 1
            answers.setdefault(v, set()).add((r.get("llm"), r.get("prompt")))
            agents.setdefault(v, set()).add(r.get("llm"))
    read = [v for v in cites if (vids.get(v) or {}).get("transcript") == "read"]
    short = [v for v in cites if (vids.get(v) or {}).get("transcript") == "too_short"]
    yt_answers = set().union(*answers.values()) if answers else set()
    read_answers = set().union(*[answers[v] for v in read]) if read else set()
    roll = {}
    for v in read:
        for h in (vids[v].get("houses") or {}):
            roll[h] = roll.get(h, 0) + 1
    tracked = doc.get("_houses_tracked") or sorted(roll)
    hsel = ""
    if house:
        hsel = next((h for h in tracked if h.lower() == house.strip().lower()), "")
        if not hsel:
            raise ValueError(f"house '{house}' is not tracked; tracked houses: {', '.join(tracked)}")
    items = []
    for v in cites:
        e = vids.get(v) or {"transcript": "none"}
        if only_read and e.get("transcript") != "read":
            continue
        if hsel and hsel not in (e.get("houses") or {}):
            continue
        if channel_contains and channel_contains.lower() not in (e.get("channel") or "").lower():
            continue
        items.append({"video_url": f"https://www.youtube.com/watch?v={v}",
                      "channel": (e.get("channel") or "").strip() or None, "title": (e.get("title") or "")[:140] or None,
                      "transcript": e.get("transcript"),
                      **({"link_status": e["link_status"]} if e.get("link_status") else {}),
                      "times_cited": cites[v], "answers_citing": len(answers[v]),
                      "agents_citing": sorted(a for a in agents[v] if a),
                      **({"houses_named": dict(sorted((e.get("houses") or {}).items(),
                                                      key=lambda kv: (-kv[1], kv[0]))),
                          "brand_excerpts": e.get("brand_excerpts") or []}
                         if e.get("transcript") == "read" else {})})
    items.sort(key=lambda x: (-x["answers_citing"], -x["times_cited"], x["video_url"]))
    co = {}
    if hsel:
        for it in items:
            for h in it.get("houses_named") or {}:
                if h != hsel:
                    co[h] = co.get(h, 0) + 1
    lim = max(1, min(limit, 50))
    off = max(0, offset)
    page = items[off:off + lim]
    return {**_label(slug, p),
            "filter": {"house": hsel or None, "channel_contains": channel_contains or None,
                       "only_read": only_read or None},
            "coverage": {"scope": "answers to unbranded questions",
                         "unbranded_answers": len(unb),
                         "answers_citing_youtube_videos": len(yt_answers),
                         "distinct_cited_videos": len(cites),
                         "transcripts_read": len(read),
                         "transcript_too_short": len(short),
                         "no_transcript_retrieved": len(cites) - len(read) - len(short),
                         "answers_citing_a_read_video": len(read_answers),
                         "minimum_transcript_chars": doc.get("_floor_chars")},
            "house_rollup": {"unit": f"videos naming the house, of {len(read)} read",
                             "videos": dict(sorted(roll.items(), key=lambda kv: (-kv[1], kv[0]))),
                             "houses_tracked": tracked},
            "matching_videos": len(items),
            **({"co_named_rollup": {
                "unit": f"videos that also name the house, of {len(items)} read videos naming {hsel}",
                "videos": dict(sorted(co.items(), key=lambda kv: (-kv[1], kv[0])))}} if hsel else {}),
            "videos": page,
            "videos_scope": f"rows {off + 1}-{off + len(page)} of {len(items)} matching videos "
                            "(page with offset); do NOT aggregate from this slice, use "
                            "house_rollup and coverage, which cover the full set",
            "next_offset": off + lim if off + lim < len(items) else None,
            "transcript_source": doc.get("_note"),
            "excerpt_note": "Excerpts are verbatim auto-generated captions. Claims in them are the "
                            "creator's, not innate c3's; spellings are as captioned.",
            "convention": _convention(p)}


def _prompt_class_map(pa, pb):
    """prompt text -> class label for the comparison. Taken from whichever run
    carries `prompt_classes` (a payload converted from an earlier collection
    keeps its intents: branded / competitor / unbranded); prompts match by
    exact text, so one run's map applies to both. Without one, the split is
    prompt_sets' branded / unbranded. Returns (map, source_note)."""
    for p, which in ((pa, "run_a"), (pb, "run_b")):
        m = p.get("prompt_classes")
        if isinstance(m, dict) and m:
            return {k: str(v) for k, v in m.items()}, f"prompt_classes recorded on {which}"
    for p, which in ((pa, "run_a"), (pb, "run_b")):
        ps = p.get("prompt_sets") or {}
        if ps.get("branded") or ps.get("unbranded"):
            m = {q: "branded" for q in (ps.get("branded") or [])}
            m.update({q: "unbranded" for q in (ps.get("unbranded") or [])})
            return m, f"prompt_sets branded/unbranded on {which}"
    return {}, "no prompt classes on either run"


def _by_class(pa, pb, pat):
    """Named-in-prose answers per prompt class, both runs, over every shared
    prompt (branded included). The figure the board quotes (e.g. 3 of 300
    category answers, 11 of 100 vendor-comparison answers) with denominators."""
    cmap, note = _prompt_class_map(pa, pb)
    if not cmap:
        return None
    rows_a = pa.get("all_responses") or []
    rows_b = pb.get("all_responses") or []
    shared = {r.get("prompt") for r in rows_a} & {r.get("prompt") for r in rows_b}
    out = {}
    for label in sorted(set(cmap.values())):
        qs = {q for q, c in cmap.items() if c == label and q in shared}
        def _count(rows):
            sel = [r for r in rows if r.get("prompt") in qs]
            named = sum(1 for r in sel if pat.search(URLISH_RE.sub(" ", r.get("response") or "")))
            return {"named_in_prose": named, "of": len(sel)}
        out[label] = {"prompts": len(qs), "run_a": _count(rows_a), "run_b": _count(rows_b)}
    return {"classes": out, "class_source": note,
            "counting": "brand named in the answer text with URLs stripped; one count per answer; "
                        "all shared prompts of the class, both runs, same pattern"}


def _method_caveat(pa, pb):
    """Method notes recorded on either payload (an earlier-method baseline,
    a comparability caveat). Reported, never enforced."""
    parts = []
    for p, which in ((pa, "run_a"), (pb, "run_b")):
        note = p.get("method_note")
        comp = p.get("comparability") or {}
        cav = comp.get("caveat") if isinstance(comp, dict) else None
        if note:
            parts.append(f"{which}: {note}")
        if cav:
            parts.append(f"{which} comparability: {cav}")
    return " | ".join(parts) if parts else None


@server.tool()
def compare_runs(slug_a: str, slug_b: str) -> dict:
    """Deltas between two runs of the same audit series. Both runs are
    recomputed from raw answers under ONE convention at query time (stored
    aggregates are not comparable across runs). Prompts are matched by exact
    text; unmatched prompts are listed, not silently dropped. Deltas come
    with denominators and a measurement note — no causal language: a
    movement of <=1 agent on a single prompt is within observed run-to-run
    variation on this instrument."""
    pa, pb = _payload(slug_a), _payload(slug_b)
    if (pa.get("brand") or "").strip().lower() != (pb.get("brand") or "").strip().lower():
        raise ValueError("compare_runs is for two runs of the same audit series; "
                         f"these are '{pa.get('brand')}' and '{pb.get('brand')}'")
    # ONE pattern for both runs. Aliases can differ between runs (the pipeline
    # can add one, e.g. a portfolio brand); using each run's own alias list
    # would smuggle convention drift back in — the exact failure this tool
    # exists to prevent. Alias set = the intersection across both runs.
    common_aliases = sorted({a for a in (pa.get("brand_aliases") or []) if isinstance(a, str)} &
                            {a for a in (pb.get("brand_aliases") or []) if isinstance(a, str)})
    forms = [pa.get("brand") or ""] + common_aliases
    pat_a = pat_b = _forms_to_pattern(forms)
    _, unb_a, _ = _split_rows(pa)
    _, unb_b, _ = _split_rows(pb)
    def _ungrounded(rows):
        return sum(1 for r in rows if "grounded" in r and not r.get("grounded"))

    def per_prompt(rows, pat):
        m = {}
        for r in rows:
            d = m.setdefault(r.get("prompt"), {"agents_mentioning": [], "agents_named_prose": [], "n": 0})
            d["n"] += 1
            t = r.get("response") or ""
            if pat.search(t):
                d["agents_mentioning"].append(r.get("llm"))
                if pat.search(URLISH_RE.sub(" ", t)):
                    d["agents_named_prose"].append(r.get("llm"))
        return m

    A, B = per_prompt(unb_a, pat_a), per_prompt(unb_b, pat_b)
    shared = sorted(set(A) & set(B))
    only_a, only_b = sorted(set(A) - set(B)), sorted(set(B) - set(A))
    def _state(agent, d):
        if agent in d["agents_named_prose"]:
            return "named_in_prose"
        if agent in d["agents_mentioning"]:
            return "cited_links_only"
        return "absent"

    prompts = []
    for q in shared:
        a, b = A[q], B[q]
        agents = sorted(set(a["agents_mentioning"]) | set(b["agents_mentioning"]) |
                        set(a["agents_named_prose"]) | set(b["agents_named_prose"]))
        transitions = []
        for ag in agents:
            sa, sb = _state(ag, a), _state(ag, b)
            if sa != sb:
                transitions.append({"agent": ag, "run_a": sa, "run_b": sb})
        prompts.append({
            "prompt": q,
            "run_a": {"mentioning": sorted(a["agents_mentioning"]), "of": a["n"],
                      "named_prose": sorted(a["agents_named_prose"])},
            "run_b": {"mentioning": sorted(b["agents_mentioning"]), "of": b["n"],
                      "named_prose": sorted(b["agents_named_prose"])},
            # Three states per agent: named_in_prose > cited_links_only > absent.
            # A transition between ANY two states is a change — including
            # named_in_prose -> cited_links_only, where the mention count holds
            # steady while the name leaves the answer text (presence decaying
            # into the citations). Tracking `mentioning` alone is blind to it.
            "agent_transitions": transitions,
        })
    n_trans = sum(len(p["agent_transitions"]) for p in prompts)
    tot_a = sum(len(A[q]["agents_mentioning"]) for q in shared)
    tot_b = sum(len(B[q]["agents_mentioning"]) for q in shared)
    den_a = sum(A[q]["n"] for q in shared)
    den_b = sum(B[q]["n"] for q in shared)
    # Per-class recount over ALL shared prompts (branded included), named in
    # prose only. The class map comes from whichever run carries
    # `prompt_classes` (prompt text -> label such as branded / competitor /
    # unbranded); prompts are matched by exact text, so one run's map applies
    # to both. Without a map, the split is prompt_sets' branded / unbranded.
    by_class = _by_class(pa, pb, pat_a)
    # A method caveat travels with the comparison when either run records one
    # (an earlier-method baseline, for instance). It never blocks the numbers.
    caveat = _method_caveat(pa, pb)
    return {
        **({"method_caveat": caveat} if caveat else {}),
        "run_a": {**_label(slug_a, pa), "ungrounded_answers": _ungrounded(unb_a)},
        "run_b": {**_label(slug_b, pb), "ungrounded_answers": _ungrounded(unb_b)},
        "convention": {
            "server_build": SERVER_BUILD,
            "build_check": _build_state()[0],
            **({"stale_server": _build_state()[1]} if _build_state()[1] else {}),
            "scope": "unbranded answers, prompts matched by exact text",
            "brand_forms": forms,
            "counting": "recomputed at query time from raw answers: ONE word-boundary "
                        "pattern (brand + aliases common to both runs) applied to both; "
                        "named_prose = same match on the answer text with URLs stripped. "
                        "Answers that ran without live web retrieval are counted but "
                        "reported per run in ungrounded_answers — treat a run with "
                        "nonzero ungrounded answers as only partially comparable",
            "why_recompute": "stored aggregates reflect the counting rules of their era; "
                             "raw answers are stable, so both runs are recounted under this "
                             "one convention"},
        "shared_prompts": len(shared), "prompts_only_in_a": only_a, "prompts_only_in_b": only_b,
        "agents_with_state_changes": n_trans,
        "state_definitions": {"named_in_prose": "brand named in the answer text",
                              "cited_links_only": "brand appears only inside cited link URLs",
                              "absent": "no brand presence in the answer"},
        "brand_presence_total": {"run_a": {"answers": tot_a, "of": den_a},
                                 "run_b": {"answers": tot_b, "of": den_b}},
        **({"named_in_prose_by_class": by_class} if by_class else {}),
        "per_prompt": prompts,
        "measurement_note": "A movement of <=1 agent on a single prompt is within observed "
                            "run-to-run variation on this instrument. This tool reports what "
                            "changed, not why.",
    }


@server.tool()
def request_rerun(slug: str, reason: str = "") -> dict:
    """File a request for a fresh data collection with the operator. This tool
    NEVER runs anything itself: re-runs use the same prompt set verbatim, are
    quality-gated, and are reviewed before delivery. Typical turnaround is
    within 2 business days."""
    cfg = _cfg()
    if slug not in cfg["_by_slug"]:
        raise ValueError("slug not in this client's audit list")
    with open(REQUESTS_LOG, "a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "client": cfg.get("client"), "slug": slug,
                            "reason": reason[:500]}) + "\n")
    return {"status": "requested", "slug": slug, "convention": _build_block(),
            "what_happens_next": "The operator reviews the request, runs the same prompt set "
                                 "verbatim, quality-gates the result, and the new run appears "
                                 "in list_audits. Typical turnaround: within 2 business days."}


# Tool registry for the hosted HTTP dispatcher (app.py): name -> callable +
# description + input schema. The callables are the same functions the stdio
# server exposes; hosted and local can never diverge on behavior.
def _fn(obj):
    return getattr(obj, "fn", obj)


_S = {"type": "string"}
_I = {"type": "integer"}
_B = {"type": "boolean"}
TOOLS_REG = {
    "list_audits": (_fn(list_audits), {"type": "object", "properties": {}, "required": []}),
    "get_audit": (_fn(get_audit),
                  {"type": "object", "properties": {"slug": _S}, "required": ["slug"]}),
    "query_citations": (_fn(query_citations),
                        {"type": "object", "properties": {
                            "slug": _S, "domain": _S, "agent": _S, "prompt_contains": _S,
                            "limit": _I,
                            "prompt_class": {"type": "string", "enum": ["branded", "unbranded"]},
                            "brand_in_answer": {"type": "string",
                                                "enum": ["named", "named_prose", "named_first",
                                                         "absent"]},
                            "source_type": _S, "url_contains": _S,
                            "group_by": {"type": "string", "enum": ["domain"]}},
                         "required": ["slug"]}),
    "outlet_profile": (_fn(outlet_profile),
                       {"type": "object", "properties": {"slug": _S, "domain": _S},
                        "required": ["slug", "domain"]}),
    "get_responses": (_fn(get_responses),
                      {"type": "object", "properties": {"slug": _S, "prompt_contains": _S,
                                                        "agent": _S, "max_chars": _I},
                       "required": ["slug"]}),
    "get_page_evidence": (_fn(get_page_evidence),
                          {"type": "object", "properties": {
                              "slug": _S, "only_missing_brand": _B, "limit": _I, "offset": _I,
                              "url_contains": _S, "title_contains": _S, "source_type": _S,
                              "sort": {"type": "string", "enum": ["times_cited"]}},
                           "required": ["slug"]}),
    "get_video_transcripts": (_fn(get_video_transcripts),
                              {"type": "object", "properties": {
                                  "slug": _S, "house": _S, "channel_contains": _S,
                                  "only_read": _B, "limit": _I, "offset": _I},
                               "required": ["slug"]}),
    "compare_runs": (_fn(compare_runs),
                     {"type": "object", "properties": {"slug_a": _S, "slug_b": _S},
                      "required": ["slug_a", "slug_b"]}),
    "request_rerun": (_fn(request_rerun),
                      {"type": "object", "properties": {"slug": _S, "reason": _S},
                       "required": ["slug"]}),
}
TOOL_DESCRIPTIONS = {n: (_fn_obj.__doc__ or "").strip()
                     for n, (_fn_obj, _sch) in TOOLS_REG.items()}


if __name__ == "__main__":
    server.run()
