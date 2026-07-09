# LLM Inference Engine

HuggingFace에 공개된 LLM을 직접 로드하고 실행하는 추론 엔진입니다.
HuggingFace `transformers` 라이브러리 없이 PyTorch로 모델을 직접 구현하여 실행합니다.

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

### 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--model` | `gpt2` | 모델명 (`gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl` 또는 HF repo ID) |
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

## 프로젝트 구조

```
src/llm_inference/
├── cli.py               # 명령행 인터페이스
├── llm.py               # 고수준 API (LLM 클래스)
├── model.py             # GPT-2 모델 구현
├── weight_loader.py     # HuggingFace → 텐서 가중치 로딩
├── tokenizer.py         # tiktoken 기반 BPE 토크나이저
├── sampler.py           # 샘플링 전략 (greedy, top-k, top-p)
└── hub/
    └── config.py        # config.json 다운로드 및 파싱
```

## 의존성

- `torch` — 텐서 연산
- `safetensors` — 가중치 파일 로딩
- `huggingface_hub` — HuggingFace Hub에서 모델 다운로드
- `tiktoken` — BPE 토크나이저

## 라이선스

MIT
