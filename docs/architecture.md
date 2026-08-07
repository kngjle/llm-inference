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
│  config 로드 → 모델 레지스트리 디스패치 →   │
│  가중치 로드 → 토크나이저(AutoTokenizer)   │
│  → generate()/generate_stream()          │  stop 파라미터, 토큰 단위 yield
│    ← autoregressive loop                 │
└────────┬─────────────────────────────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌──────────┐ ┌──────────────────────────────┐
│ Tokenizer│ │  Model Forward               │  models/: model_type으로 디스패치
│AutoToken-│ │  (nn.Module, per-model)      │  gpt2.py / llama.py
│izer(1회) │ │  각 모델의 load_weights()     │
└──────────┘ └────────┬─────────────────────┘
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
               │   Detokenizer    │  AutoTokenizer: token IDs → 텍스트
               └──────────────────┘
                        ▼
                   Output Text
```

## 컴포넌트

### llm.py
고수준 API인 `LLM` 클래스를 제공합니다. 내부에서 config 로드, 모델 생성, 가중치 로드, 토크나이저 생성을 한 번에 처리하고 `generate()`/`generate_stream()`이 공통 생성 루프 `_iter_tokens()`로 자동회귀 생성을 수행합니다. CLI와 Python API 모두 이 클래스를 통해 엔진을 사용합니다.
생성 시 디바이스(`device`)를 `None`으로 설정하면, Apple Silicon MPS 가용 여부에 따라 `mps` 또는 `cpu` 디바이스를 자동으로 감지하여 설정합니다.
`config.json`의 `model_type`으로 `models/`의 `MODEL_REGISTRY`에서 모델 클래스를 조회하고, `AutoTokenizer.from_pretrained(repo_id)`로 토크나이저를 생성합니다.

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

### models/
아키텍처별 모델 구현을 담는 디렉토리입니다. `config.json`의 `model_type`으로 디스패치합니다.

`models/__init__.py`의 `MODEL_REGISTRY`가 아키텍처명(`gpt2`, `llama`)을 모델 클래스에 매핑하며, `LLM`이 이를 조회합니다.

- **models/gpt2.py** — GPT-2 아키텍처 (기존 `model.py`에서 이동). CausalSelfAttention, MLP, TransformerBlock, GPT2Model은 `nn.Module` 기반이며 `transformers`에 의존하지 않습니다. KV cache를 지원하며, 학습된 위치 임베딩 `wpe`를 `start_pos`로 인덱싱합니다.
- **models/llama.py** — LLaMA 아키텍처. RMSNorm, RoPE(llama3 스케일링, transformers `rotate_half` 관례), GQA, SwiGLU, tied embedding(`logits = h @ embed_tokens.weight.T`). KV cache를 지원하며 `new_cache(max_len)`로 호출별 캐시를 생성하고 `forward(input_ids, start_pos, cache)`로 prefill/decode를 수행합니다.

### KV cache

autoregressive 생성 루프에서 매 토큰마다 전체 시퀀스를 재계산하지 않도록,
K/V를 캐시하여 decode step을 1-token forward로 줄입니다. GPT-2와 LLaMA 모두 적용됩니다.

```
LLM.generate(prompt) / generate_stream()
  → _iter_tokens(): 캐시 생성·자동회귀 루프
  → model.new_cache(min(max_seq_len, prompt_len + max_tokens + 1))   # 호출별 동적 할당
  → prefill: model.forward(전체 prompt, start_pos=0, cache)          # 1회, causal mask
  → decode 반복: model.forward(새 토큰 1개, start_pos=새 토큰 위치(시퀀스 길이-1), cache)
      → GPT-2: wpe 위치 임베딩을 start_pos로 인덱싱, 캐시는 n_head 전체 저장
      → LLaMA: RoPE freqs_cis[start_pos:start_pos+T], GQA 캐시는 n_kv_heads만 저장
```

- **호출별 캐시 객체**: 공통 생성 루프 `_iter_tokens`가 `model.new_cache(max_len)`으로
  레이어별 `(k_cache, v_cache)` 텐서 리스트를 생성해 `forward(input_ids, start_pos, cache)`에 전달.
  모델 내부 버퍼가 아니라 호출별 객체이므로 서버의 동시 요청 간 캐시 오염이 없습니다 (batch size 1 가정).
- **동적 할당**: LLaMA 3.2는 `max_position_embeddings=131072` 전체 preallocate 시 fp32 기준
  ~8.6GB가 되므로 `min(max_seq_len, prompt_len + max_tokens + 1)`만큼만 할당합니다.
- **아키텍처별 위치 인코딩**: GPT-2는 `wpe`(학습된 절대 위치)를 `start_pos`로 인덱싱하고
  캐시에 `n_head` 전체를 저장하며, LLaMA는 RoPE `freqs_cis[start_pos:start_pos+T]`로
  인덱싱하고 GQA 캐시에는 `n_kv_heads`만 저장한 뒤 attention 시 repeat_interleave합니다.
- **fallback**: `prompt_len + max_tokens >= max_seq_len`이면 기존(비캐시) 루프로
  자동 전환합니다 (RoPE/wpe 인덱스·캐시 크기 초과 방지).

각 모델은 `load_weights(self, repo_id)` 메서드로 HuggingFace Hub에서 `model.safetensors`를 다운로드하여 파라미터에 로드합니다 (예: GPT-2의 Conv1D → `nn.Linear` 변환). 기존 `weight_loader.py`의 로딩 로직이 모델별 메서드로 이동했습니다.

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
LLM("meta-llama/Llama-3.2-1B")
    → repo_id 결정
    → hub/config.py: config.json 다운로드 (model_type 추출)
    → MODEL_REGISTRY[model_type] → 모델 클래스 선택 (gpt2.py / llama.py)
    → 모델 생성
    → 모델의 load_weights(repo_id): model.safetensors 다운로드 → 파라미터 로딩
    → AutoTokenizer.from_pretrained(repo_id) 생성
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
| `transformers` | 토크나이저 (AutoTokenizer), 참조 golden 생성 | 직접 BPE/SentencePiece 구현 |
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
Golden 생성은 엔진과 동일한 디바이스(`mps`/`cpu`)와 `dtype=float32`로 수행합니다. 디바이스가 다르면 수치 차이로 greedy 생성 궤적이 달라질 수 있어(예: CPU는 "visited", MPS는 "populous") golden과 엔진의 디바이스 일치가 필요합니다.

`--save` 플래그로 평가 결과를 `eval/results/{model}.json`에 저장할 수 있습니다.
이후 `--save` 없이 실행하면 이전 저장 결과와 자동으로 diff를 비교하여
각 메트릭의 절대 변화량과 백분율(%)을 출력합니다.
`eval/results/`는 `.gitignore`에 등록되어 git에서 추적되지 않습니다.

## 확장 설계

모델 레지스트리 기반으로 아키텍처를 확장합니다:

```
models/
├── __init__.py    # MODEL_REGISTRY: 아키텍처명 → 모델 클래스 매핑
├── gpt2.py        # GPT-2 아키텍처
└── llama.py       # LLaMA 아키텍처 (RMSNorm, RoPE, GQA, SwiGLU)
```

새 아키텍처는 `models/<arch>.py`에 모델 클래스와 `load_weights(repo_id)`를 구현하고
`MODEL_REGISTRY`에 등록하면 `LLM`이 자동으로 디스패치합니다. (예정: Mistral, Qwen 등)
