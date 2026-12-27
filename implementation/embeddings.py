
import time
import requests

from langchain_core.embeddings import Embeddings


class JinaEmbeddings(Embeddings):

    def __init__(
        self,
        api_key: str,
        model: str = "jina-embeddings-v5-text-small"
    ):
        if not api_key:
            raise ValueError("JINA_API_KEY is missing.")

        self.api_key = api_key
        self.model = model
        self.url = "https://api.jina.ai/v1/embeddings"

    def _embed(
        self,
        texts: list[str],
        task: str
    ) -> list[list[float]]:

        all_embeddings = []
        batch_size = 8
        max_attempts = 5

        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]

            payload = {
                "model": self.model,
                "task": task,
                "normalized": True,
                "input": batch
            }

            for attempt in range(max_attempts):

                try:
                    response = requests.post(
                        self.url,
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json"
                        },
                        json=payload,
                        timeout=(15, 180)
                    )

                except requests.exceptions.Timeout:
                    if attempt == max_attempts - 1:
                        raise RuntimeError(
                            "Jina API request timed out "
                            "after 5 attempts."
                        )

                    wait = 5 * (2 ** attempt)

                    print(
                        f"Jina API timed out. "
                        f"Attempt {attempt + 1}/{max_attempts}. "
                        f"Retrying in {wait} seconds..."
                    )

                    time.sleep(wait)
                    continue

                except requests.exceptions.ConnectionError:
                    if attempt == max_attempts - 1:
                        raise RuntimeError(
                            "Could not connect to the Jina API "
                            "after 5 attempts."
                        )

                    wait = 5 * (2 ** attempt)

                    print(
                        f"Jina connection failed. "
                        f"Attempt {attempt + 1}/{max_attempts}. "
                        f"Retrying in {wait} seconds..."
                    )

                    time.sleep(wait)
                    continue

                if response.status_code in (429, 500, 502, 503, 504):

                    if attempt == max_attempts - 1:
                        raise RuntimeError(
                            f"Jina API error {response.status_code} "
                            f"after 5 attempts: {response.text}"
                        )

                    retry_after = response.headers.get("Retry-After")

                    try:
                        wait = (
                            float(retry_after)
                            if retry_after
                            else 5 * (2 ** attempt)
                        )
                    except ValueError:
                        wait = 5 * (2 ** attempt)

                    print(
                        f"Jina API returned {response.status_code}. "
                        f"Attempt {attempt + 1}/{max_attempts}. "
                        f"Retrying in {wait:.1f} seconds..."
                    )

                    time.sleep(wait)
                    continue

                if not response.ok:
                    raise RuntimeError(
                        f"Jina API error {response.status_code}: "
                        f"{response.text}"
                    )

                data = response.json()["data"]

                data.sort(key=lambda item: item["index"])

                all_embeddings.extend(
                    item["embedding"] for item in data
                )

                break

            print(
                f"Embedded "
                f"{min(start + batch_size, len(texts))}"
                f"/{len(texts)} chunks"
            )

        return all_embeddings

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        return self._embed(
            texts,
            "retrieval.passage"
        )

    def embed_query(
        self,
        text: str
    ) -> list[float]:

        return self._embed(
            [text],
            "retrieval.query"
        )[0]
