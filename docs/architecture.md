# Architecture

## 전체 흐름

```
User Input
    │
    ▼
┌──────────────────┐
│      CLI         │  cli.py: 명령행 인자 처리
│  (argparse)      │  --model, --prompt, --temperature, --top-k, --top-p
└────────┬─────────┘
         │
         ▼
┌─────────────────────────────────────┐
│           LLM class                 │  llm.py: 고수준 API
│  config 로드 → 모델 생성 →           │
│  가중치 로드 → 토크나이저 생성        │
│  → generate() ← autoregressive loop │
└────────┬────────────────────────────┘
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

### cli.py
명령행 인자를 파싱하고 `LLM` 클래스를 통해 엔진을 실행합니다.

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

## 의존성

| 패키지 | 용도 | 대안 |
|---|---|---|
| `torch` | 텐서 연산, nn.Module | numpy (순수 NumPy 구현 가능) |
| `safetensors` | 가중치 파일 로딩 | pickle (보안 위험) |
| `huggingface_hub` | HF Hub 모델 다운로드 | 직접 HTTP 요청 |
| `tiktoken` | BPE 토크나이저 | 직접 BPE 구현 |

## 평가 (Evaluation)

추론 엔진의 정확성, 성능, 자원 효율성을 측정합니다. 엔진 외부에 위치한 독립적인 평가 도구입니다.

| 평가 | E2E 메트릭 | 설명 |
|------|-----------|------|
| correctness | match rate | golden 출력과 생성 결과 문자열 일치율 |
| performance | tokens/sec | 전체 생성 속도 (3회 평균) |
| efficiency | peak memory (MB) | 프로세스 최대 RSS |

```bash
# 전체 평가
uv run python -m eval.run --model gpt2

# 정확성 기준 출력(golden) 갱신
uv run python -m eval.run --model gpt2 --update-golden
```

Golden은 `eval/golden/<model>.json`에 저장되며 git으로 관리됩니다.

## 확장 설계 (예정)

모델 레지스트리 기반으로 확장하여 LLaMA, Mistral 등 다양한 아키텍처를 지원할 예정입니다:

```
models/
├── registry.py    # 아키텍처명 → 모델 클래스 매핑
├── gpt2.py        # GPT-2 아키텍처
└── llama.py       # LLaMA 아키텍처 (예정)
```
