# ADR-0005: OpenAI-Compatible HTTP API

**Status:** Accepted

## Context

CLI와 Python API만으로는 VSCode Copilot 확장, LangChain, 기타 OpenAI 클라이언트 도구와의 통합이 불가능했습니다. OpenAI API 형식과 호환되는 HTTP 서버가 필요했습니다.

요구사항:
- `POST /v1/chat/completions` — 채팅 형식 완성 (messages → response)
- SSE streaming — 토큰 단위 실시간 전송
- `stop` 파라미터 — 생성 중단 조건
- `GET /v1/models` — 모델 조회

## Decision

### FastAPI + uvicorn

FastAPI를 HTTP 프레임워크로 선택했습니다:
- Pydantic 기반 요청/응답 자동 검증 — OpenAI API 스펙을 타입 안전하게 구현
- async 네이티브 — SSE streaming을 `AsyncGenerator`로 구현 가능
- `/docs`에서 Swagger UI 자동 생성
- Starlette 기반으로 비교적 가벼움

ASGI 서버는 `uvicorn[standard]`를 사용합니다.

### SSE streaming

별도의 SSE 라이브러리 없이 FastAPI의 `StreamingResponse`로 직접 구현했습니다:
- 첫 chunk: `delta.role = "assistant"` (OpenIA 포맷 규칙)
- 중간 chunks: `delta.content`에 각 토큰의 텍스트 delta
- 마지막 chunk: `finish_reason = "stop"`
- 종료: `data: [DONE]`

### Chat template

HuggingFace `tokenizer_config.json`의 `chat_template` (Jinja2)을 지원합니다.
템플릿이 없으면 ChatML 형식(`<|im_start|>`)을 기본값으로 사용합니다.

### stop 파라미터

`LLM.generate()`와 `LLM.generate_stream()` 모두 `stop` 파라미터를 지원합니다:
- 문자열 또는 문자열 배열
- 각 생성 단계 후 누적 텍스트에 stop string 포함 여부 검사
- 발견 시 즉시 생성 중단 (stop string은 응답에 포함되지 않음)

### LLM.generate_stream()

기존 `generate()`와 autoregressive loop을 공유하는 제너레이터 버전:
- 각 토큰의 텍스트 delta를 `yield`
- stop string, EOS 토큰 감지 시 `return`으로 제너레이터 종료

## Consequences

### 장점
- OpenAI API 클라이언트와 완전 호환 (streaming 포함)
- 기존 CLI는 전혀 변경 없이 그대로 사용 가능
- `LLM` 클래스 재사용으로 중복 코드 최소화
- stop 파라미터로 생성 제어 가능

### 단점
- HTTP 의존성 3개 추가 (fastapi, uvicorn, jinja2)
- 서버 모드에서만 사용하는 의존성이지만 `pip install`에 항상 포함

## Alternatives

| 대안 | 기각 이유 |
|---|---|
| Starlette 직접 사용 | 요청 검증, 에러 처리, 문서화를 수동 구현해야 함 |
| aiohttp | 비공식 포맷, OpenAI API와 불일치 가능성, 문서화 자동화 없음 |
| Flask | 동기식, SSE streaming 구현 복잡 |
| HTTP 내장 라이브러리 (`http.server`) | 너무 저수준, 유지보수 어려움 |
