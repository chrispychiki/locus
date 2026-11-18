"""A refusal: what was asked cannot be done as asked, and the message says what would make it doable. Code below an entry point raises it and leaves the process alone; each entry point decides what a refusal ends, and a console script ends with the message as its exit message."""


class Refused(Exception):
    """What was asked cannot be done as asked; the message says what would make it doable."""
