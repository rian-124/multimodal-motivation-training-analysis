import random

SINONIM = {
    "senang": ["bahagia", "gembira", "suka"],
    "semangat": ["antusias", "bergairah", "bersemangat"],
    "fokus": ["konsentrasi", "perhatian", "terfokus"],
    "paham": ["mengerti", "memahami", "faham"],
    "jelas": ["terang", "gamblang", "mudah dipahami"],
    "menarik": ["seru", "asyik", "mengasyikkan"],
    "malas": ["enggan", "tidak bersemangat", "lesu"],
    "bosan": ["jenuh", "muak", "suntuk"],
    "ngantuk": ["mengantuk", "lelah", "capek"],
    "sulit": ["susah", "rumit", "kompleks"],
    "mudah": ["gampang", "simpel", "sederhana"],
    "bagus": ["baik", "hebat", "mantap"],
    "cukup": ["lumayan", "memadai", "sedang"],
    "kurang": ["minim", "sedikit", "tidak cukup"],
    "termotivasi": ["terdorong", "terinspirasi", "terpacu"],
    "aktif": ["giat", "rajin", "tekun"],
    "pasif": ["diam", "tidak aktif", "pendiam"],
    "pusing": ["bingung", "mumet", "pening"],
    "lelah": ["capek", "penat", "letih"],
    "tertarik": ["berminat", "penasaran", "ingin tahu"],
}


def augment_text(text, n_augment=2):
    """Augmentasi teks dengan penggantian sinonim."""

    results = []

    words = text.lower().split()

    for _ in range(n_augment):
        new_words = []
        for word in words:
            if word in SINONIM and random.random() > 0.5:
                new_words.append(random.choice(SINONIM[word]))
            else:
                new_words.append(word)
        results.append(" ".join(new_words))

    return results