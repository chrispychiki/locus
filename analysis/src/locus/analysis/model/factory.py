"""The only place a model name becomes a client.

An analysis call carries dozens of rendered screenshots, so every client is vision-capable, on a transport where the model's context is the actual limit: nothing between the caller and the model may bound how much visual evidence fits in a call, and nothing may drop images from a request that otherwise succeeds. Which client speaks to a card is its `conversation` declaration, which picks the card's type (cards.py); the client is built from that type here. A new client is a Conversation subclass (protocol.py), a card type in cards.Card, and its case here and in every other reader that matches on a card's type.
"""

from typing import assert_never

from .cards import GeminiCard, LocalCard, declared_card
from .gemini import GeminiConversation
from .openai_compat import OpenAICompatConversation
from .protocol import Conversation


def make_conversation(
    model_name: str, system_prompt: str, *, record_dir, **kwargs
) -> Conversation:
    """record_dir is where the conversation's transcript lands — stated by the motion that creates the conversation, beside the output it produces. There is no unrecorded model-bound conversation."""
    kwargs["record_dir"] = record_dir
    match declared_card(model_name):
        case GeminiCard() as card:
            return GeminiConversation(system_prompt, card=card, **kwargs)
        case LocalCard() as card:
            return OpenAICompatConversation(system_prompt, card=card, **kwargs)
        case card:
            assert_never(card)
