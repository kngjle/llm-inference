import json

from huggingface_hub import hf_hub_download
from jinja2 import Template

DEFAULT_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n"
    "{% endfor %}"
    "<|im_start|>assistant\n"
)


def load_chat_template(repo_id: str) -> Template | None:
    try:
        path = hf_hub_download(repo_id=repo_id, filename="tokenizer_config.json")
        with open(path) as f:
            config = json.load(f)
        template_str = config.get("chat_template")
        if template_str:
            return Template(template_str)
    except Exception:
        pass
    return None


def apply_chat_template(messages: list[dict], template: Template | None) -> str:
    if template is None:
        template = Template(DEFAULT_CHAT_TEMPLATE)
    return template.render(messages=messages)
