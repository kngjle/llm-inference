# LLM Inference Engine

HuggingFace에 공개된 LLM을 직접 로드하고 실행하는 추론 엔진입니다.
HuggingFace `transformers` 라이브러리 없이 PyTorch로 모델을 직접 구현하여 실행합니다.

## 주요 기능

- HuggingFace에 공개된 LLM을 transformers 없이 PyTorch로 직접 구현하여 실행
- GPT-2, LLaMA 3.2 지원 (`config.json`의 `model_type`으로 자동 선택)
- **KV cache**: prefill 후 decode step을 새 토큰 1개 forward로 줄여 autoregressive
  생성을 가속. 요청 단위 캐시라 서버 동시 요청 간 간섭 없음
- OpenAI 호환 API 서버 (채팅/스트리밍)

## 설치

```bash
git clone <url>
cd llm-inference
uv sync
```

## 사용법

### CLI

```bash
# GPT-2 Small (기본)
uv run python -m llm_inference --prompt "Once upon a time" --max-tokens 50 --top-p 0.9

# GPT-2 Medium
uv run python -m llm_inference --model gpt2-medium --prompt "Hello" --max-tokens 100

# LLaMA 3.2 1B
uv run python -m llm_inference --model meta-llama/Llama-3.2-1B --prompt "Hello" --max-tokens 100

# Sampling 옵션
uv run python -m llm_inference --prompt "Hello" --temperature 0.8 --top-p 0.9
uv run python -m llm_inference --prompt "Hello" --temperature 0.7 --top-k 40
```

### Python API

```python
from llm_inference.llm import LLM

llm = LLM("gpt2")
output = llm.generate("Once upon a time", max_tokens=50, top_p=0.9)
print(output)

# 또는 __call__ 사용
output = llm("Hello", max_tokens=100, temperature=0.8)
```

### OpenAI 호환 API 서버

OpenAI API 형식과 호환되는 HTTP 서버를 실행할 수 있습니다.

```bash
# 서버 실행 (기본: http://127.0.0.1:8000)
uv run python -m llm_inference serve --port 8000 --model gpt2

# 포트/호스트/디바이스 지정
uv run python -m llm_inference serve --host 0.0.0.0 --port 8080 --model gpt2-medium --device mps
```

#### 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|------|
| `GET` | `/health` | 헬스체크 |
| `GET` | `/v1/models` | 모델 목록 |
| `GET` | `/v1/models/{model}` | 모델 상세 |
| `POST` | `/v1/chat/completions` | 채팅 완성 (stream/non-stream) |

#### curl 예제

```bash
# 채팅 완성 (non-streaming)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt2",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 50,
    "temperature": 0.8
  }'

# 채팅 완성 (streaming)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt2",
    "messages": [{"role": "user", "content": "Count to 5"}],
    "stream": true,
    "max_tokens": 100
  }'

# 헬스체크
curl http://localhost:8000/health
```

### 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--model` | `gpt2` | 모델명 (`gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`, `meta-llama/Llama-3.2-1B` 또는 HF repo ID) |
| `--device` | `None` | 실행 디바이스 (`mps`, `cpu`, `cuda`; 기본값: 자동 감지) |
| `--prompt` | `Once upon a time` | 시작 텍스트 |
| `--max-tokens` | `50` | 생성할 최대 토큰 수 |
| `--temperature` | `1.0` | 샘플링 온도 (높을수록 다양함) |
| `--top-k` | `None` | Top-k 샘플링 |
| `--top-p` | `None` | Nucleus 샘플링 |

## 지원 모델

| 모델 | config | 가중치 |
|---|---|---|
| GPT-2 (Small) | 12 layers, 768 dim, 12 heads | 124M |
| GPT-2 Medium | 24 layers, 1024 dim, 16 heads | 355M |
| GPT-2 Large | 36 layers, 1280 dim, 20 heads | 774M |
| GPT-2 XL | 48 layers, 1600 dim, 25 heads | 1.5B |
| LLaMA 3.2 (1B) | 16 layers, 2048 dim, 32 heads, GQA (8 kv-heads) | 1.2B |

GPT-2 계열은 `gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl` 단축명을 지원하며,
LLaMA 등 다른 모델은 HF repo ID(`meta-llama/Llama-3.2-1B`)로 지정합니다.
`config.json`의 `model_type`으로 모델 아키텍처를 자동 선택합니다.

## 프로젝트 구조

```
src/llm_inference/
├── cli.py               # 명령행 인터페이스 (CLI + serve 서브커맨드)
├── llm.py               # 고수준 API (LLM 클래스, generate/generate_stream)
├── models/              # 아키텍처별 모델 구현 (config.model_type으로 디스패치)
│   ├── __init__.py      # MODEL_REGISTRY
│   ├── gpt2.py          # GPT-2 모델 구현
│   └── llama.py         # LLaMA 모델 구현 (RMSNorm, RoPE, GQA, SwiGLU)
├── sampler.py           # 샘플링 전략 (greedy, top-k, top-p)
├── api_models.py        # OpenAI 호환 Pydantic 요청/응답 모델
├── chat_template.py     # HuggingFace chat template (Jinja2) 렌더러
├── server.py            # FastAPI 앱 (OpenAI 호환 엔드포인트)
└── hub/
    └── config.py        # config.json 다운로드 및 파싱

eval/
├── run.py               # 통합 실행기 (--save로 기준 저장, 자동 diff)
├── correctness.py       # 정확성 평가
├── performance.py       # 성능 평가
├── efficiency.py        # 자원 효율성 평가
├── results/             # 저장된 평가 결과 (git 미추적)
└── golden/              # 기준 출력 (git 추적)
    ├── gpt2.json
    └── meta-llama-Llama-3.2-1B.json
```

## 의존성

- `torch` — 텐서 연산
- `safetensors` — 가중치 파일 로딩
- `huggingface_hub` — HuggingFace Hub에서 모델 다운로드
- `transformers` — 토크나이저 (`AutoTokenizer`), 참조 golden 생성
- `fastapi` — HTTP API 프레임워크
- `uvicorn[standard]` — ASGI 서버
- `jinja2` — HuggingFace chat template 렌더링

## 평가 (Evaluation)

추론 엔진의 정확성, 성능, 자원 효율성을 측정합니다.

### 평가 기준

| 평가 | E2E 메트릭 | 설명 |
|------|-----------|------|
| correctness | match rate | golden(참조 모델 출력)과 생성 결과 문자열 일치율 |
| performance | TTFT, ITL, throughput | TTFT(첫 토큰 시간), ITL(token 간 지연 분포), tokens/s |
| efficiency | peak_rss_mb, peak_gpu_mem_mb | 프로세스 최대 RSS(메인 메모리) 및 GPU 예약 메모리(VRAM/MPS driver allocated) Peak 측정 |

Golden은 `eval/golden/<model>.json`에 저장되며 git으로 관리됩니다.
Golden은 HuggingFace `transformers`로 생성한 참조 출력이며, 우리 엔진 구현이 참조와 동일한 출력을 내는지 검증합니다.
Golden 생성은 엔진과 동일한 디바이스(`mps`/`cpu`), `dtype=float32`로 수행합니다.

### 실행

```bash
# 첫 평가 (baseline 저장, 기본적으로 디바이스 자동 감지)
uv run python -m eval.run --model gpt2 --save

# 특정 디바이스를 지정하여 평가 및 저장
uv run python -m eval.run --model gpt2 --device cpu --save
uv run python -m eval.run --model gpt2 --device mps --save

# 개선 후 이전 baseline과 비교 (저장 없음)
uv run python -m eval.run --model gpt2

# baseline 갱신
uv run python -m eval.run --model gpt2 --save

# performance 단독 실행 (옵션 변경 가능)
uv run python -m eval.performance --model gpt2 --prompt-tokens 500 --num-runs 10

# 참조 모델(transformers)로 golden 강제 재생성 후 비교
uv run python -m eval.run --model gpt2 --update-golden
```

`--save`로 저장된 결과는 `eval/results/{model}.json`에 기록되며,
이후 `--save` 없이 실행하면 이전 결과와의 차이(diff)를 자동으로 출력합니다.
diff는 각 메트릭의 절대 변화량과 백분율(%)을 함께 표시하며, GPU 메모리 사용 내역도 비교 대상에 포함됩니다.

## 라이선스

MIT
