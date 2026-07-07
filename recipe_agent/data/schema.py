from dataclasses import dataclass, field


@dataclass
class Recipe:
    """One retrieval unit: a whole recipe, per the architecture's chunking decision
    (recipe_agent_architecture.md §2) — splitting per-line hurts more than it helps
    at this corpus's recipe lengths.
    """

    id: str
    title: str
    link: str
    source: str
    ner_tags: list[str]
    raw_ingredients: list[str]
    normalized_ingredients: list[str]
    quantity_flagged: bool  # True if any ingredient line looked like a mangled fraction
    directions: list[str]

    @property
    def retrieval_text(self) -> str:
        """Title + ingredients + directions concatenated with light structure — the
        text that gets embedded and BM25-indexed, and the text handed to the LLM
        as this recipe's data block.
        """
        ingredients_block = "\n".join(f"- {line}" for line in self.normalized_ingredients)
        directions_block = "\n".join(f"{i + 1}. {step}" for i, step in enumerate(self.directions))
        return (
            f"Title: {self.title}\n\nIngredients:\n{ingredients_block}\n\nDirections:\n{directions_block}"
        )

    def to_metadata(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "link": self.link,
            "source": self.source,
            "ner_tags": ",".join(self.ner_tags),
        }
