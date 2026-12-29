"""Unit tests for SarvamChatAgent (SSE + tools + stop_run), HermesRunsAgentBackend, and SarvamPrismIntentGate."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from conftest import TEST_HERMES_KEY, TEST_SARVAM_KEY, make_mock_httpx_client
from hermes_sarvam.interfaces.agent import AgentEventType
from hermes_sarvam.vad import SarvamPrismIntentGate
from modules.agent.hermes_runs.module import HermesRunsAgentBackend
from modules.agent.sarvam_chat.module import SarvamChatAgent


def _sse_body(chunks: list[dict[str, Any] | str]) -> bytes:
    lines: list[str] = []
    for item in chunks:
        if isinstance(item, str):
            lines.append(f"data: {item}\n\n")
        else:
            lines.append(f"data: {json.dumps(item, ensure_ascii=False)}\n\n")
    return "".join(lines).encode("utf-8")


def test_sarvam_chat_streaming_sse_and_history() -> None:
    captured_req: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_req["path"] = request.url.path
        captured_req["sub_key"] = request.headers.get("api-subscription-key")
        captured_req["auth"] = request.headers.get("authorization")
        captured_req["body"] = json.loads(request.read().decode("utf-8"))
        sse = _sse_body(
            [
                {"choices": [{"delta": {"content": "[warm] Namaste! "}}]},
                {"choices": [{"delta": {"content": "Aaj main aapki kya madad karoon?"}}]},
                "[DONE]",
            ]
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    async def _run() -> None:
        agent = SarvamChatAgent()
        await agent.load({"api_key": TEST_SARVAM_KEY, "model": "sarvam-105b"})
        assert agent.is_ready() is True
        await agent._client.aclose()  # type: ignore[union-attr]
        agent._client = make_mock_httpx_client(handler)

        events = [
            ev
            async for ev in agent.stream_turn(
                "Hello bhai",
                session_id="sess-1",
                system_prefix="Be brief.",
                language_code="hi-IN",
            )
        ]

        types = [e.type for e in events]
        assert types == [
            AgentEventType.RUN_STARTED,
            AgentEventType.TEXT_DELTA,
            AgentEventType.TEXT_DELTA,
            AgentEventType.RUN_COMPLETED,
        ]
        assert events[-1].text == "[warm] Namaste! Aaj main aapki kya madad karoon?"
        assert captured_req["path"] == "/v2/chat/completions"
        assert captured_req["sub_key"] == TEST_SARVAM_KEY
        assert captured_req["auth"] == f"Bearer {TEST_SARVAM_KEY}"
        assert captured_req["body"]["model"] == "sarvam-105b"
        assert captured_req["body"]["stream"] is True
        sys_msg = captured_req["body"]["messages"][0]["content"]
        assert "Hindi (hi-IN)" in sys_msg

        hist = agent.get_history("sess-1")
        assert len(hist) == 2
        assert hist[0] == {"role": "user", "content": "Hello bhai"}
        assert "Namaste!" in hist[1]["content"]
        await agent.unload()

    asyncio.run(_run())


def test_sarvam_chat_tool_calling_roundtrip_all_three_tools(tmp_path: Path) -> None:
    sample_pdf = tmp_path / "invoice.pdf"
    sample_pdf.write_bytes(b"%PDF-1.4\n%Mock Indian invoice\n")

    chat_round = 0
    seen_paths: list[str] = []
    tool_messages_sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_round
        path = request.url.path
        seen_paths.append(path)

        if path == "/v2/chat/completions":
            body = json.loads(request.read().decode("utf-8"))
            chat_round += 1
            if chat_round == 1:
                sse = _sse_body(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_tr",
                                                "function": {
                                                    "name": "translate_indian_text",
                                                    "arguments": json.dumps(
                                                        {
                                                            "text": "Good morning",
                                                            "target_language_code": "ta-IN",
                                                        }
                                                    ),
                                                },
                                            },
                                            {
                                                "index": 1,
                                                "id": "call_doc",
                                                "function": {
                                                    "name": "parse_indian_document",
                                                    "arguments": json.dumps(
                                                        {
                                                            "file_path": str(sample_pdf),
                                                            "language": "en-IN",
                                                        }
                                                    ),
                                                },
                                            },
                                            {
                                                "index": 2,
                                                "id": "call_lang",
                                                "function": {
                                                    "name": "get_supported_languages",
                                                    "arguments": "{}",
                                                },
                                            },
                                        ]
                                    }
                                }
                            ]
                        },
                        "[DONE]",
                    ]
                )
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

            tool_messages_sent.extend(m for m in body["messages"] if m.get("role") == "tool")
            sse2 = _sse_body(
                [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "content": "Vanakkam! Your invoice total is 450 rupees across 11 TTS languages."
                                }
                            }
                        ]
                    },
                    "[DONE]",
                ]
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse2)

        if path == "/translate":
            req_json = json.loads(request.read().decode("utf-8"))
            assert req_json["model"] == "mayura:v1"
            assert req_json["target_language_code"] == "ta-IN"
            return httpx.Response(
                200,
                json={"translated_text": "காலை வணக்கம்", "source_language_code": "en-IN"},
            )

        if path == "/doc-ai/v1/job/parse":
            return httpx.Response(200, json={"job_id": "job-42", "status": "pending"})

        if path == "/doc-ai/v1/job/job-42/status":
            return httpx.Response(200, json={"job_id": "job-42", "status": "completed"})

        if path == "/doc-ai/v1/job/job-42/results":
            return httpx.Response(200, json={"markdown": "# Invoice\nTotal: Rs. 450"})

        return httpx.Response(404, text=f"Unhandled {path}")

    async def _run() -> None:
        agent = SarvamChatAgent()
        await agent.load(
            {
                "api_key": TEST_SARVAM_KEY,
                "doc_parse_poll_interval_s": 0.05,
                "allowed_doc_dirs": [str(tmp_path)],
            }
        )
        await agent._client.aclose()  # type: ignore[union-attr]
        agent._client = make_mock_httpx_client(handler)

        events = [ev async for ev in agent.stream_turn("Translate, parse invoice, list languages")]

        started_tools = [e.tool for e in events if e.type == AgentEventType.TOOL_STARTED]
        completed_tools = [
            (e.tool, e.is_error) for e in events if e.type == AgentEventType.TOOL_COMPLETED
        ]
        assert started_tools == [
            "translate_indian_text",
            "parse_indian_document",
            "get_supported_languages",
        ]
        assert completed_tools == [
            ("translate_indian_text", False),
            ("parse_indian_document", False),
            ("get_supported_languages", False),
        ]
        assert chat_round == 2
        assert "/translate" in seen_paths
        assert "/doc-ai/v1/job/parse" in seen_paths
        assert "/doc-ai/v1/job/job-42/status" in seen_paths
        assert "/doc-ai/v1/job/job-42/results" in seen_paths

        tool_map = {m["name"]: json.loads(m["content"]) for m in tool_messages_sent}
        assert tool_map["translate_indian_text"]["translated_text"] == "காலை வணக்கம்"
        assert "Rs. 450" in tool_map["parse_indian_document"]["content"]
        assert tool_map["get_supported_languages"]["tts_count"] == 11
        assert tool_map["get_supported_languages"]["stt_count"] >= 22

        # Verify sensitive / invalid file paths are rejected safely
        env_file = tmp_path / ".env"
        env_file.write_text("DUMMY=1", encoding="utf-8")
        with pytest.raises(ValueError, match="not permitted"):
            await agent.tool_parse_indian_document(str(env_file))

        bad_ext = tmp_path / "script.py"
        bad_ext.write_text("print(1)", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported document extension"):
            await agent.tool_parse_indian_document(str(bad_ext))

        await agent.unload()

    asyncio.run(_run())


def test_sarvam_chat_stop_run_cancels_in_flight_stream() -> None:
    class _SlowSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for i in range(1, 6):
                payload = json.dumps({"choices": [{"delta": {"content": f"part-{i} "}}]})
                yield f"data: {payload}\n\n".encode("utf-8")
                await asyncio.sleep(0.02)
            yield b"data: [DONE]\n\n"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SlowSSEStream(),
        )

    async def _run() -> None:
        agent = SarvamChatAgent()
        await agent.load({"api_key": TEST_SARVAM_KEY})
        await agent._client.aclose()  # type: ignore[union-attr]
        agent._client = make_mock_httpx_client(handler)

        deltas: list[str] = []
        run_id = ""
        stopped = False
        async for ev in agent.stream_turn("Tell me a long story", session_id="cancel-sess"):
            if ev.type == AgentEventType.RUN_STARTED:
                run_id = ev.run_id
            elif ev.type == AgentEventType.TEXT_DELTA:
                deltas.append(ev.text)
                if not stopped:
                    stopped = await agent.stop_run(run_id)

        assert stopped is True
        assert 1 <= len(deltas) < 5
        # Unknown run_id returns False cleanly
        assert await agent.stop_run("nonexistent-run") is False
        # Cancelled turn should not commit partial text to history
        assert agent.get_history("cancel-sess") == []
        await agent.unload()

    asyncio.run(_run())


def test_sarvam_chat_placeholder_key_emits_error_event() -> None:
    async def _run() -> None:
        agent = SarvamChatAgent()
        await agent.load({"api_key": "your_sarvam_api_key_here"})
        assert agent.is_ready() is False
        events = [ev async for ev in agent.stream_turn("Hi")]
        assert len(events) == 1
        assert events[0].type == AgentEventType.ERROR
        assert "SARVAM_API_KEY" in events[0].text
        await agent.unload()

    asyncio.run(_run())


def test_hermes_runs_backend_language_injection_and_approval_contract() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8")) if request.content else {}
        seen.append({"method": request.method, "path": request.url.path, "body": body})
        if request.url.path == "/v1/runs":
            return httpx.Response(200, json={"run_id": "run-99"})
        if request.url.path == "/v1/runs/run-99/events":
            sse = (
                'event: approval.request\ndata: {"request_id":"req-7","execution_generation":3,'
                '"command":"ls","description":"List files"}\n\n'
                'event: message.delta\ndata: {"delta":"Ho gaya!"}\n\n'
                'event: run.completed\ndata: {"output":"Ho gaya!"}\n\n'
            ).encode("utf-8")
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        if request.url.path in ("/v1/runs/run-99/approval", "/v1/runs/run-99/stop"):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    async def _run() -> None:
        backend = HermesRunsAgentBackend()
        await backend.load({"base_url": "http://127.0.0.1:8642", "api_key": TEST_HERMES_KEY})
        await backend._client.aclose()  # type: ignore[union-attr]
        backend._client = make_mock_httpx_client(handler, base_url="http://127.0.0.1:8642")

        events = [
            ev
            async for ev in backend.stream_turn(
                "Files dikhao",
                session_id="s-1",
                system_prefix="Voice mode.",
                language_code="hi-IN",
            )
        ]
        assert any(e.type == AgentEventType.APPROVAL_REQUEST and e.execution_generation == 3 for e in events)
        assert any(e.type == AgentEventType.TEXT_DELTA and e.text == "Ho gaya!" for e in events)
        assert "Hindi (hi-IN)" in seen[0]["body"]["instructions"]

        ok = await backend.respond_approval("run-99", "once", approval_id="req-7", execution_generation=3)
        assert ok is True
        approval_body = next(x["body"] for x in seen if x["path"] == "/v1/runs/run-99/approval")
        assert set(approval_body.keys()) == {"request_id", "execution_generation", "choice"}
        assert approval_body == {"request_id": "req-7", "execution_generation": 3, "choice": "once"}

        assert await backend.stop_run("run-99") is True
        await backend.unload()

    asyncio.run(_run())


def test_sarvam_prism_intent_gate_multilingual_and_fallbacks() -> None:
    responses: list[httpx.Response] = []
    seen_payloads: list[dict[str, Any]] = []
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        seen_payloads.append(json.loads(request.read().decode("utf-8")))
        return responses.pop(0)

    async def _run() -> None:
        # 1. Placeholder key disables Prism cleanly without network calls
        gate_off = SarvamPrismIntentGate(api_key="your_sarvam_api_key_here")
        assert gate_off.is_available is False
        assert await gate_off.classify("ab so jao") == "none"

        # 2. Live-configured Prism gate with mocked /v2/systemone responses
        client = make_mock_httpx_client(handler)
        gate = SarvamPrismIntentGate(
            api_key=TEST_SARVAM_KEY,
            model="sarvam-prism",
            client=client,
        )
        assert gate.is_available is True

        # Dismiss in Hinglish via /v2/systemone noul
        responses.append(
            httpx.Response(
                200,
                json={"model": "sarvam-prism", "answers": {"dismiss": {"type": "noul", "noul": 0.89}}},
            )
        )
        assert await gate.classify("abhi ke liye band karo") == "dismiss"
        assert seen_paths[-1] == "/v2/systemone"
        assert seen_payloads[-1]["model"] == "sarvam-prism"
        assert seen_payloads[-1]["questions"]["dismiss"]["type"] == "noul"

        # Below-threshold noul returns "none"
        responses.append(
            httpx.Response(
                200,
                json={"model": "sarvam-prism", "answers": {"dismiss": {"type": "noul", "noul": 0.12}}},
            )
        )
        assert await gate.classify("aaj mausam kaisa hai") == "none"

        # Approve/deny during pending approval via /v2/systemone choice
        responses.append(
            httpx.Response(
                200,
                json={
                    "model": "sarvam-prism",
                    "answers": {
                        "intent": {
                            "type": "choice",
                            "choice": "approve",
                            "confidence": 0.92,
                            "probabilities": {"approve": 0.94, "deny": 0.02, "dismiss": 0.01, "none": 0.03},
                        }
                    },
                },
            )
        )
        assert await gate.classify("haan bilkul chalao", pending_approval=True) == "approve"
        assert seen_payloads[-1]["questions"]["intent"]["type"] == "choice"

        responses.append(
            httpx.Response(
                200,
                json={
                    "model": "sarvam-prism",
                    "answers": {
                        "intent": {
                            "type": "choice",
                            "choice": "deny",
                            "confidence": 0.90,
                            "probabilities": {"approve": 0.02, "deny": 0.91, "dismiss": 0.02, "none": 0.05},
                        }
                    },
                },
            )
        )
        assert await gate.classify("vendaam niruthu", pending_approval=True) == "deny"

        # Chat-completions fallback response still supported; approve suppressed outside pending_approval
        responses.append(
            httpx.Response(200, json={"choices": [{"message": {"content": "approve"}}]})
        )
        assert await gate.classify("haan", pending_approval=False) == "none"

        # Upstream HTTP error degrades gracefully to "none"
        responses.append(httpx.Response(503, text="Service unavailable"))
        assert await gate.classify("stop", pending_approval=False) == "none"

        # Long conversational utterance (> 16 words) bypasses Prism
        count_before = len(seen_payloads)
        long_msg = " ".join(["word"] * 20)
        assert await gate.classify(long_msg) == "none"
        assert len(seen_payloads) == count_before

        await client.aclose()

    asyncio.run(_run())


def test_sarvam_chat_find_and_read_local_files_and_security(tmp_path: Path) -> None:
    note_file = tmp_path / "meeting_notes_q4.md"
    note_file.write_text("# Q4 Notes\nLaunch Titli voice assistant.", encoding="utf-8")
    pdf_file = tmp_path / "2022.acl-long.581.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%mock\n")
    secret_env = tmp_path / ".env"
    secret_env.write_text("SARVAM_API_KEY=do_not_read", encoding="utf-8")
    secret_cred = tmp_path / "credentials.json"
    secret_cred.write_text('{"token": "nope"}', encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/doc-ai/v1/job/parse":
            return httpx.Response(200, json={"job_id": "job-acl", "job_state": "pending"})
        if request.url.path == "/doc-ai/v1/job/job-acl/status":
            return httpx.Response(200, json={"job_id": "job-acl", "job_state": "completed"})
        if request.url.path == "/doc-ai/v1/job/job-acl/results":
            return httpx.Response(200, json={"markdown": "# ACL 2022 Paper\nAbstract summary."})
        return httpx.Response(404, text="not found")

    async def _run() -> None:
        agent = SarvamChatAgent()
        await agent.load(
            {
                "api_key": TEST_SARVAM_KEY,
                "allowed_doc_dirs": [str(tmp_path)],
                "doc_parse_poll_interval_s": 0.05,
            }
        )
        agent._client = make_mock_httpx_client(handler)

        # 1. find_local_files discovers notes + PDF while excluding .env and credentials.json
        listed = await agent.tool_find_local_files(query="", folder="all")
        names = [item["name"] for item in listed["files"]]
        assert "meeting_notes_q4.md" in names
        assert "2022.acl-long.581.pdf" in names
        assert ".env" not in names
        assert "credentials.json" not in names

        # 2. Fuzzy query finds ACL paper without full path
        acl_res = await agent.tool_find_local_files(query="acl", extension="pdf")
        assert acl_res["count"] == 1
        assert acl_res["files"][0]["name"] == "2022.acl-long.581.pdf"

        # 3. read_local_file resolves short filename for text file
        read_note = await agent.tool_read_local_file("meeting_notes_q4.md")
        assert "Launch Titli voice assistant." in read_note["content"]

        # 4. read_local_file delegates PDFs automatically to Sarvam Vision (handling job_state!)
        read_pdf = await agent.tool_read_local_file("acl")
        assert read_pdf["file"] == "2022.acl-long.581.pdf"
        assert "ACL 2022 Paper" in read_pdf["content"]

        # 5. Sensitive files remain strictly blocked
        with pytest.raises(ValueError, match="not permitted"):
            await agent.tool_read_local_file(str(secret_env))
        with pytest.raises(ValueError, match="not permitted"):
            await agent.tool_read_local_file(str(secret_cred))

        await agent.unload()

    asyncio.run(_run())


def test_sarvam_chat_web_search_and_weather_tools() -> None:
    def web_handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if "bing.com" in host:
            xml = (
                '<?xml version="1.0" encoding="utf-8"?><rss version="2.0"><channel>'
                "<item><title>Sarvam AI Official Site</title>"
                "<link>https://www.sarvam.ai</link>"
                "<description>India full-stack sovereign AI platform.</description></item>"
                "</channel></rss>"
            )
            return httpx.Response(200, text=xml)
        if "news.google.com" in host:
            xml = (
                '<?xml version="1.0" encoding="utf-8"?><rss version="2.0"><channel>'
                "<item><title>Sarvam AI announces new funding</title>"
                "<link>https://news.example/sarvam</link>"
                "<description><b>Breaking</b> news from Bengaluru.</description>"
                "<pubDate>Tue, 29 Dec 2026 10:00:00 GMT</pubDate></item>"
                "</channel></rss>"
            )
            return httpx.Response(200, text=xml)
        if "wikipedia.org" in host:
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {
                                "title": "Sarvam AI",
                                "snippet": "Indian <span class='searchmatch'>AI</span> company.",
                            }
                        ]
                    }
                },
            )
        if "geocoding-api.open-meteo.com" in host:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "name": "Bengaluru",
                            "admin1": "Karnataka",
                            "country": "India",
                            "latitude": 12.97,
                            "longitude": 77.59,
                        }
                    ]
                },
            )
        if "api.open-meteo.com" in host:
            return httpx.Response(
                200,
                json={
                    "current": {
                        "temperature_2m": 24.5,
                        "apparent_temperature": 25.0,
                        "relative_humidity_2m": 62,
                        "wind_speed_10m": 11.2,
                        "weather_code": 2,
                        "time": "2026-12-29T23:30",
                    }
                },
            )
        return httpx.Response(404, text="not found")

    async def _run() -> None:
        agent = SarvamChatAgent()
        await agent.load({"api_key": TEST_SARVAM_KEY})
        agent._web_client = make_mock_httpx_client(web_handler)

        res = await agent.tool_web_search("Sarvam AI", category="news", max_results=5)
        assert res["count"] == 3
        sources = [r["source"] for r in res["results"]]
        assert sources[0] == "google_news"
        assert "bing" in sources
        assert "wikipedia" in sources
        assert "<b>" not in res["results"][0]["snippet"]

        wx = await agent.tool_get_weather("Bengaluru")
        assert wx["location"] == "Bengaluru, Karnataka, India"
        assert wx["temperature_c"] == 24.5
        assert wx["condition"] == "Partly cloudy"

        await agent.unload()

    asyncio.run(_run())
