import re
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from src.exceptions.invariant_error import InvariantError

factory = StopWordRemoverFactory()
stopword = factory.create_stop_word_remover()


def clean_text(text):

    if text is None or str(text).strip() == "":
        raise InvariantError("Text tidak boleh kosong")

    text = str(text).lower()

    text = re.sub(r"[^\w\s]", "", text)

    text = stopword.remove(text)

    return text.strip()