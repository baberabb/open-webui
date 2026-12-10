import hashlib
import hmac
import json
from dataclasses import dataclass

from open_webui.env import WEBUI_SECRET_KEY
from open_webui.utils.misc import get_output_text, sanitize_data_for_db
from open_webui.utils.session_records import normalize_tool_output


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def append_history(history: str, message: dict) -> str:
    fields = ('id', 'role', 'content', 'output', 'files', 'contextSummary')
    data = {key: message[key] for key in fields if message.get(key)}
    meta = message.get('meta') or {}
    if meta.get('voice'):
        data['voice'] = meta['voice']
    return digest([history, data])


@dataclass
class ResponsesChatState:
    user_id: str
    chat_id: str
    history: str
    previous_history: str
    anchor: dict | None
    # Digest and length of the prepared non-system messages before the new user message.
    prefix: tuple[str, int] | None = None
    non_streaming_response: tuple[str, str] | None = None

    def _signature(self, response_id: str, route: str, history: str) -> str:
        value = digest(['responses-chat', self.user_id, self.chat_id, route, history, response_id])
        return hmac.new(WEBUI_SECRET_KEY.encode(), value.encode(), 'sha256').hexdigest()

    def previous_response_id(self, route: str) -> str | None:
        if not self.anchor:
            return None
        response_id = self.anchor.get('id')
        signature = self.anchor.get('signature')
        if isinstance(response_id, str) and isinstance(signature, str) and signature.isascii():
            if hmac.compare_digest(signature, self._signature(response_id, route, self.previous_history)):
                return response_id
        return None

    def completed_turn(self, response: tuple[str, str] | None, message_id: str, output: list) -> dict | None:
        if response is None:
            return None
        response_id, route = response
        message = sanitize_data_for_db(
            {'id': message_id, 'role': 'assistant', 'content': get_output_text(output), 'output': output}
        )
        message['output'] = normalize_tool_output(message['output'])
        history = append_history(self.history, message)
        return {'id': response_id, 'signature': self._signature(response_id, route, history)}


def get_chat_state(request, message_id: str | None) -> ResponsesChatState | None:
    return getattr(request.state, 'responses_chat_states', {}).get(message_id)
