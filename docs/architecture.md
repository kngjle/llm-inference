# Architecture

## 전체 흐름

```
User Input (CLI)              HTTP Request (Server)
    │                              │
    ▼                              ▼
┌──────────────────┐    ┌──────────────────────┐
│      CLI         │    │     Server            │  server.py: FastAPI 앱
│  (argparse)      │    │  /v1/chat/completions │  messages → chat_template → prompt
│  --model, --pro… │    │  /v1/models, /health  │  OpenAI 호환 JSON (stream/non-stream)
└────────┬─────────┘    └──────────┬───────────┘
         │                         │
         └──────────┬──────────────┘
                    ▼
┌──────────────────────────────────────────┐
│           LLM class                      │  llm.py: 고수준 API
│  config 로드 → 모델 생성 →                │
│  가중치 로드 → 토크나이저 생성             │
│  → generate()/generate_stream()          │  stop 파라미터, 토큰 단위 yield
│    ← autoregressive loop                 │
└────────┬─────────────────────────────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌──────────┐ ┌──────────────────┐
│ Tokenizer│ │  Model Forward   │  model.py: GPT-2 forward pass
│(최초 1회)│ │  (nn.Module)     │  Embedding → 12×Block → LN_f → LM Head
└──────────┘ └────────┬─────────┘
                      │ logits
                      ▼
              ┌──────────────────┐
              │    Sampler       │  sampler.py: 다음 토큰 선택
              │ greedy/top-k/p   │  greedy, top-k, top-p + temperature
              └────────┬─────────┘
                       │ next token
                       ▼
                   ┌─────────┐
                   │ EOS?    │ ← 반복 (autoregressive loop in LLM.generate)
                   └────┬────┘
                        ▼
              ┌──────────────────┐
              │   Detokenizer    │  tokenizer.py: token IDs → 텍스트
              └──────────────────┘
                        ▼
                   Output Text
```

## 컴포넌트

### llm.py
고수준 API인 `LLM` 클래스를 제공합니다. 내부에서 config 로드, 모델 생성, 가중치 로드, 토크나이저 생성을 한 번에 처리하고 `generate()` 메서드로 자동회귀 생성 루프를 실행합니다. CLI와 Python API 모두 이 클래스를 통해 엔진을 사용합니다.
생성 시 디바이스(`device`)를 `None`으로 설정하면, Apple Silicon MPS 가용 여부에 따라 `mps` 또는 `cpu` 디바이스를 자동으로 감지하여 설정합니다.

### cli.py
명령행 인자를 파싱하고 `LLM` 클래스를 통해 엔진을 실행합니다.
`serve` 서브커맨드로 OpenAI 호환 API 서버를 실행할 수 있습니다.

### server.py
FastAPI 기반 HTTP 서버로 OpenAI API와 호환되는 엔드포인트를 제공합니다:

- `POST /v1/chat/completions` — 채팅 완성 (non-streaming 및 SSE streaming)
- `GET /v1/models` — 모델 목록
- `GET /v1/models/{model}` — 모델 상세 정보
- `GET /health` — 헬스체크

내부에서 `chat_template.py`로 messages → prompt를 변환하고 `llm.py`의 `generate()` / `generate_stream()`을 호출합니다.

### api_models.py
Pydantic 기반 요청/응답 모델로 OpenAI API 스펙을 따릅니다:
- `ChatCompletionRequest`, `ChatCompletionResponse` — non-streaming
- `ChatCompletionChunk`, `DeltaMessage` — streaming (SSE)
- `ModelInfo`, `ModelList` — 모델 조회

### chat_template.py
HuggingFace `tokenizer_config.json`의 `chat_template` (Jinja2)을 로드하여 messages 리스트를 모델 입력 프롬프트로 변환합니다. 템플릿이 없으면 ChatML 형식(`<|im_start|>`)을 기본값으로 사용합니다.

### model.py
GPT-2 아키텍처를 PyTorch로 직접 구현합니다. 모든 레이어(CausalSelfAttention, MLP, TransformerBlock, GPT2Model)는 `nn.Module`을 상속받아 구현되어 있으며, HuggingFace `transformers`에 의존하지 않습니다.

### weight_loader.py
HuggingFace Hub에서 `model.safetensors`를 다운로드하여 모델 파라미터에 로드합니다. HF GPT-2의 Conv1D 가중치 포맷을 PyTorch `nn.Linear` 포맷으로 변환합니다.

### tokenizer.py
OpenAI `tiktoken`을 사용한 BPE(Byte Pair Encoding) 토크나이저. 텍스트를 token ID로 인코딩하고, token ID를 텍스트로 디코딩합니다.

### sampler.py
다음 토큰을 선택하는 샘플링 전략을 제공합니다:
- **Greedy**: 가장 확률이 높은 토큰 선택
- **Top-k**: 확률 상위 k개 중에서 샘플링
- **Top-p (nucleus)**: 누적 확률이 p에 도달하는 최소 토큰 집합에서 샘플링

### hub/config.py
HuggingFace Hub에서 `config.json`을 다운로드하고 파싱합니다. `model_type`, `architectures` 등의 필드를 추출하여 모델 설정에 사용합니다.

## 데이터 흐름

### 1. 모델 로딩

```
LLM("gpt2")
    → repo_id 결정
    → hub/config.py: config.json 다운로드
    → GPTConfig.from_hf_config(config_dict)
    → GPT2Model(config) 생성
    → weight_loader: model.safetensors 다운로드
    → 모델 파라미터에 가중치 로딩
    → GPT2Tokenizer 생성
```

### 2. 텍스트 생성

```
llm.generate("Hello world")
  → tokenizer.encode → [15496, 995]
  → model.forward([15496, 995]) → logits
  → sampler(logits) → next_token
  → [15496, 995, next_token] (LLM.generate 내부에서 반복)
  → tokenizer.decode → "Hello world, I am..."
```

### 3. API 요청 처리

```
POST /v1/chat/completions {"messages": [{"role":"user","content":"Hello"}]}
  → chat_template.py: messages → prompt ("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n")
  → stream=False:
      LLM.generate(prompt, stop, ...) → ChatCompletionResponse (JSON)
  → stream=True:
      LLM.generate_stream(prompt, stop, ...) → delta tokens → SSE chunks
        data: {"choices":[{"delta":{"role":"assistant"}}]}
        data: {"choices":[{"delta":{"content":"Hello"}}]}
        ...
        data: {"choices":[{"delta":{},"finish_reason":"stop"}]}
        data: [DONE]
```

## 의존성

| 패키지 | 용도 | 대안 |
|---|---|---|---|
| `torch` | 텐서 연산, nn.Module | numpy (순수 NumPy 구현 가능) |
| `safetensors` | 가중치 파일 로딩 | pickle (보안 위험) |
| `huggingface_hub` | HF Hub 모델 다운로드 | 직접 HTTP 요청 |
| `tiktoken` | BPE 토크나이저 | 직접 BPE 구현 |
| `fastapi` | HTTP API 프레임워크 | Starlette, aiohttp |
| `uvicorn[standard]` | ASGI 서버 | gunicorn, hypercorn |
| `jinja2` | Chat template 렌더링 | 직접 문자열 치환 |

## 평가 (Evaluation)

추론 엔진의 정확성, 성능, 자원 효율성을 측정합니다. 엔진 외부에 위치한 독립적인 평가 도구입니다.

| 평가 | E2E 메트릭 | 설명 |
|------|-----------|------|
| correctness | match rate | golden(참조 모델 출력)과 생성 결과 문자열 일치율 |
| performance | TTFT, ITL, throughput | generate_stream() 계측, TTFT/ITL/throughput 측정 |
| efficiency | peak_rss_mb, peak_gpu_mem_mb | CPU RSS Peak 및 GPU Reserved Memory Peak 측정 |

Golden은 `eval/golden/<model>.json`에 저장되며 git으로 관리됩니다.
Golden은 HuggingFace `transformers`로 생성한 참조 출력이며, 우리 엔진 구현이 참조와 동일한 출력을 내는지 검증합니다.

`--save` 플래그로 평가 결과를 `eval/results/{model}.json`에 저장할 수 있습니다.
이후 `--save` 없이 실행하면 이전 저장 결과와 자동으로 diff를 비교하여
각 메트릭의 절대 변화량과 백분율(%)을 출력합니다.
`eval/results/`는 `.gitignore`에 등록되어 git에서 추적되지 않습니다.

## 확장 설계 (예정)

모델 레지스트리 기반으로 확장하여 LLaMA, Mistral 등 다양한 아키텍처를 지원할 예정입니다:

```
models/
├── registry.py    # 아키텍처명 → 모델 클래스 매핑
├── gpt2.py        # GPT-2 아키텍처
└── llama.py       # LLaMA 아키텍처 (예정)
```
