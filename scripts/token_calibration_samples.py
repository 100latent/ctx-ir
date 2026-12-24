"""Sample texts for tests/data/token_calibration.json.

Each sample is model-visible text of one kind an agent context carries: prose, code,
tool results (JSON, HTML with entities, CSV, logs), identifiers and hashes, non-English
text and emoji. Keep them deterministic: the calibration test compares the heuristic
with exact counts saved for exactly these strings.
"""

import json


def _rows():
    rows = []
    for i in range(30):
        rows.append(
            {
                "id": f"row-{i}",
                "html": f'<td class="c{i}">a &amp; b &lt; {i}</td>',
                "score": i * 7,
                "active": i % 3 == 0,
            }
        )
    return json.dumps({"rows": rows})


def _search_hits():
    hits = []
    for i in range(12):
        hits.append(
            {
                "url": f"https://docs.example.com/guides/section-{i}/page-{i * 13}.html",
                "title": f"Configuring the ingestion pipeline, part {i}",
                "snippet": "Set <code>batch_size</code> to at least 64 &amp; enable "
                "&quot;retry_on_conflict&quot; for writes over 1&nbsp;MB.",
                "published": f"2026-0{1 + i % 9}-{10 + i:02d}T08:{i * 4:02d}:00Z",
            }
        )
    return json.dumps({"results": hits, "total": 1284, "took_ms": 37}, indent=2)


def _csv():
    lines = ["date,region,sku,units,unit_price,revenue"]
    for i in range(40):
        units = (i * 37) % 211 + 3
        price = 4.99 + (i % 7) * 2.5
        lines.append(
            f"2026-11-{1 + i % 28:02d},{['us-east', 'eu-west', 'ap-south'][i % 3]},"
            f"SKU-{10000 + i * 97},{units},{price:.2f},{units * price:.2f}"
        )
    return "\n".join(lines)


def _log():
    lines = []
    for i in range(25):
        lines.append(
            f"2026-12-04T13:{i:02d}:{(i * 7) % 60:02d}.{(i * 137) % 1000:03d}Z "
            f"{['INFO', 'WARN', 'ERROR', 'DEBUG'][i % 4]} "
            f"worker-{i % 5} req_id=7f3a{i:04x}c1 "
            f"latency_ms={(i * 53) % 900} path=/v1/items/{i * 1013} status={[200, 200, 429, 500][i % 4]}"
        )
    return "\n".join(lines)


def _hashes():
    import hashlib

    lines = []
    for i in range(20):
        h = hashlib.sha256(f"blob-{i}".encode()).hexdigest()
        lines.append(f"{h}  src/module_{i}.rs")
    return "\n".join(lines)


def _base64():
    import base64
    import hashlib

    raw = b"".join(hashlib.sha512(f"chunk-{i}".encode()).digest() for i in range(12))
    return base64.b64encode(raw).decode()


def _uuids():
    import uuid

    return json.dumps(
        [str(uuid.uuid5(uuid.NAMESPACE_URL, f"https://example.com/{i}")) for i in range(30)]
    )


SAMPLES = {
    "english_prose": (
        "The committee met on Tuesday to review the quarterly results. Revenue grew "
        "faster than expected, driven mostly by the new subscription tier, while costs "
        "stayed flat because the migration to the shared cluster finished early. Two "
        "members asked whether the growth would hold through the holiday season; the "
        "finance lead said the forecast already assumed a modest slowdown in December "
        "and a recovery in January. The meeting closed with a decision to revisit "
        "pricing in the spring, after the customer survey comes back."
    ),
    "english_technical": (
        "To rotate the signing key without downtime, publish the new public key to the "
        "JWKS endpoint first and wait at least one cache lifetime (the default is 15 "
        "minutes) before switching the signer. Verifiers fetch the key set lazily, so a "
        "token signed with an unknown `kid` triggers a refresh; rate-limit that refresh "
        "to avoid a thundering herd. Keep the old key published until every token it "
        "signed has expired, then remove it in a second deploy."
    ),
    "agent_system_prompt": (
        "You are a careful research agent. Cite every source with its URL. Prefer "
        "primary sources over summaries. When a tool returns an error, read the message, "
        "fix the arguments, and retry at most twice before asking the user. Never invent "
        "numbers: if a figure is missing, say so. Answer in Markdown with short headings, "
        "and put any table you produce in GitHub-flavoured Markdown."
    ),
    "markdown_doc": (
        "# Release checklist\n\n"
        "## Before tagging\n\n"
        "- [ ] `cargo fmt --all -- --check` passes\n"
        "- [ ] `cargo clippy --all-targets -- -D warnings` is clean\n"
        "- [ ] CHANGELOG has an entry under **[Unreleased]**\n\n"
        "## Tagging\n\n"
        "1. Bump `version` in `Cargo.toml` (see [SemVer](https://semver.org/)).\n"
        "2. Run `git tag -s v0.2.0 -m \"v0.2.0\"`.\n"
        "3. Push the tag: `git push origin v0.2.0`.\n\n"
        "> **Note:** crates.io publishes are permanent; yanking does not delete.\n\n"
        "| Step | Owner | ETA |\n|---|---|---|\n| Tag | release bot | 5 min |\n| Publish | maintainer | 10 min |\n"
    ),
    "rust_code": (
        "use std::collections::HashMap;\n\n"
        "/// Groups items by key, keeping insertion order within each group.\n"
        "pub fn group_by<K, V, F>(items: Vec<V>, mut key: F) -> HashMap<K, Vec<V>>\n"
        "where\n    K: std::hash::Hash + Eq,\n    F: FnMut(&V) -> K,\n{\n"
        "    let mut out: HashMap<K, Vec<V>> = HashMap::with_capacity(items.len());\n"
        "    for item in items {\n"
        "        out.entry(key(&item)).or_default().push(item);\n"
        "    }\n    out\n}\n\n"
        "#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n"
        "    fn groups_even_and_odd() {\n"
        "        let g = group_by(vec![1, 2, 3, 4, 5], |n| n % 2 == 0);\n"
        "        assert_eq!(g[&true], vec![2, 4]);\n"
        "        assert_eq!(g[&false], vec![1, 3, 5]);\n    }\n}\n"
    ),
    "python_code": (
        "import asyncio\nfrom dataclasses import dataclass, field\n\n\n"
        "@dataclass\nclass RateLimiter:\n"
        "    rate: float\n    burst: int = 10\n"
        "    _tokens: float = field(init=False)\n"
        "    _last: float = field(init=False, default=0.0)\n\n"
        "    def __post_init__(self) -> None:\n        self._tokens = float(self.burst)\n\n"
        "    async def acquire(self) -> None:\n"
        "        loop = asyncio.get_running_loop()\n"
        "        while True:\n            now = loop.time()\n"
        "            self._tokens = min(self.burst, self._tokens + (now - self._last) * self.rate)\n"
        "            self._last = now\n"
        "            if self._tokens >= 1:\n                self._tokens -= 1\n                return\n"
        "            await asyncio.sleep((1 - self._tokens) / self.rate)\n"
    ),
    "typescript_code": (
        "export interface Page<T> {\n  items: T[];\n  nextCursor?: string;\n}\n\n"
        "export async function* paginate<T>(\n"
        "  fetchPage: (cursor?: string) => Promise<Page<T>>,\n"
        "): AsyncGenerator<T, void, undefined> {\n"
        "  let cursor: string | undefined;\n  do {\n"
        "    const page = await fetchPage(cursor);\n"
        "    for (const item of page.items) yield item;\n"
        "    cursor = page.nextCursor;\n  } while (cursor !== undefined);\n}\n\n"
        "const users = await Array.fromAsync(paginate((c) => api.listUsers({ cursor: c, limit: 100 })));\n"
        "console.log(`fetched ${users.length} users`);\n"
    ),
    "yaml_config": (
        "apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: ingest-worker\n"
        "  labels:\n    app: ingest\n    tier: backend\nspec:\n  replicas: 3\n"
        "  selector:\n    matchLabels:\n      app: ingest\n  template:\n    metadata:\n"
        "      labels:\n        app: ingest\n    spec:\n      containers:\n"
        "        - name: worker\n          image: registry.example.com/ingest:1.14.2\n"
        "          resources:\n            limits:\n              cpu: \"2\"\n"
        "              memory: 4Gi\n          env:\n            - name: BATCH_SIZE\n"
        "              value: \"64\"\n            - name: RETRY_ON_CONFLICT\n"
        "              value: \"true\"\n"
    ),
    "json_tool_result_entities": _rows(),
    "json_search_results_pretty": _search_hits(),
    "csv_numbers": _csv(),
    "server_log": _log(),
    "sha256_listing": _hashes(),
    "base64_blob": _base64(),
    "uuid_list": _uuids(),
    "long_numbers": " ".join(str(3141592653589793 * (i + 7) % 10**15) for i in range(40)),
    "html_escaped": (
        "&lt;div class=&quot;card&quot;&gt;&lt;h2&gt;Tom &amp; Jerry&lt;/h2&gt;"
        "&lt;p&gt;Price: &euro;12&nbsp;&ndash;&nbsp;&euro;18 &lt;a href=&quot;"
        "/buy?id=42&amp;ref=home&quot;&gt;Buy&lt;/a&gt;&lt;/p&gt;&lt;/div&gt;\n" * 6
    ),
    "spanish": (
        "La reunión del comité se celebró el martes para revisar los resultados del "
        "trimestre. Los ingresos crecieron más rápido de lo previsto, impulsados sobre "
        "todo por la nueva suscripción, mientras que los costes se mantuvieron estables "
        "porque la migración al clúster compartido terminó antes de tiempo. Dos miembros "
        "preguntaron si el crecimiento se mantendría durante la temporada navideña."
    ),
    "german": (
        "Die Ausschusssitzung fand am Dienstag statt, um die Quartalsergebnisse zu "
        "überprüfen. Der Umsatz wuchs schneller als erwartet, vor allem dank der neuen "
        "Abonnementstufe, während die Kosten stabil blieben, weil die Migration auf den "
        "gemeinsam genutzten Cluster früher abgeschlossen wurde. Zwei Mitglieder fragten, "
        "ob das Wachstum über die Feiertage anhalten würde."
    ),
    "french": (
        "Le comité s'est réuni mardi pour examiner les résultats trimestriels. Le chiffre "
        "d'affaires a progressé plus vite que prévu, porté surtout par la nouvelle offre "
        "d'abonnement, tandis que les coûts sont restés stables grâce à la migration vers "
        "le cluster partagé, achevée en avance. Deux membres ont demandé si la croissance "
        "se maintiendrait pendant les fêtes de fin d'année."
    ),
    "russian": (
        "Комитет собрался во вторник, чтобы рассмотреть квартальные результаты. Выручка "
        "росла быстрее, чем ожидалось, в основном благодаря новому тарифу подписки, а "
        "расходы остались на прежнем уровне, потому что переход на общий кластер "
        "завершился досрочно. Два участника спросили, сохранится ли рост в праздничный сезон."
    ),
    "arabic": (
        "اجتمعت اللجنة يوم الثلاثاء لمراجعة نتائج الربع. نمت الإيرادات بوتيرة أسرع من "
        "المتوقع، مدفوعة في الغالب بفئة الاشتراك الجديدة، بينما ظلت التكاليف ثابتة لأن "
        "الانتقال إلى المجموعة المشتركة انتهى مبكرًا. وسأل عضوان عما إذا كان النمو سيستمر "
        "خلال موسم العطلات."
    ),
    "hindi": (
        "समिति ने तिमाही परिणामों की समीक्षा के लिए मंगलवार को बैठक की। राजस्व उम्मीद से "
        "तेज़ी से बढ़ा, मुख्य रूप से नए सदस्यता स्तर के कारण, जबकि लागत स्थिर रही क्योंकि "
        "साझा क्लस्टर में स्थानांतरण जल्दी पूरा हो गया। दो सदस्यों ने पूछा कि क्या यह वृद्धि "
        "छुट्टियों के मौसम में भी जारी रहेगी।"
    ),
    "chinese": (
        "委员会于周二召开会议，审查季度业绩。收入增长快于预期，主要得益于新的订阅层级，"
        "而由于向共享集群的迁移提前完成，成本保持稳定。两名成员询问这种增长能否在假日季节"
        "持续下去；财务负责人表示，预测已经假设十二月会略有放缓，一月会有所回升。"
    ),
    "japanese": (
        "委員会は火曜日に会合を開き、四半期の業績を確認しました。売上は予想を上回るペースで"
        "伸び、その大部分は新しいサブスクリプションプランによるものでした。共有クラスターへの"
        "移行が予定より早く完了したため、コストは横ばいでした。"
    ),
    "korean": (
        "위원회는 화요일에 분기 실적을 검토하기 위해 회의를 열었습니다. 매출은 주로 새로운 "
        "구독 등급 덕분에 예상보다 빠르게 성장했으며, 공유 클러스터로의 마이그레이션이 "
        "일찍 끝나 비용은 그대로 유지되었습니다."
    ),
    "emoji_chat": (
        "🚀 Shipped it! 🎉🎉 Thanks team 🙏 — next up: perf 🔥📈. "
        "Bugs found: 🐛🐛🐛 (all fixed ✅). Coffee count ☕☕☕☕. "
        "Mood: 😅➡️😎. Weekend plans: 🏔️🚴‍♀️🍕 👍👍👍"
    ),
    "whitespace_indented": "\n".join(
        " " * (4 * (i % 6)) + f"level_{i % 6}: value_{i}" for i in range(40)
    ),
    "mixed_cjk_code": (
        "// 计算用户的总积分\nfunction totalPoints(user) {\n"
        "  // ユーザーのポイントを合計する\n"
        "  return user.events.reduce((sum, e) => sum + e.points, 0); // 합계\n}\n"
    ),
    "numbered_rules": "".join(
        f"Rule {i}: shelf {i} holds part number {i * 7}.\n" for i in range(1, 61)
    ),
    "portuguese": (
        "O armazém recebeu ontem três encomendas que deveriam ter chegado na semana passada. Verificamos cada caixa, anotamos os números de série e enviamos um relatório à responsável pela logística, que prometeu responder antes de sexta-feira."
    ),
    "italian": (
        "Il magazzino ha ricevuto ieri tre spedizioni che sarebbero dovute arrivare la settimana scorsa. Abbiamo controllato ogni scatola, annotato i numeri di serie e mandato un rapporto alla responsabile della logistica."
    ),
    "dutch": (
        "Het magazijn ontving gisteren drie zendingen die vorige week hadden moeten aankomen. We hebben elke doos gecontroleerd, de serienummers genoteerd en een verslag naar de verantwoordelijke gestuurd."
    ),
    "swedish": (
        "Lagret tog igår emot tre leveranser som skulle ha kommit förra veckan. Vi kontrollerade varje låda, antecknade serienumren och skickade en rapport till den ansvariga för logistiken."
    ),
    "polish": (
        "Magazyn otrzymał wczoraj trzy przesyłki, które powinny były dotrzeć w zeszłym tygodniu. Sprawdziliśmy każde pudełko, zapisaliśmy numery seryjne i wysłaliśmy raport do osoby odpowiedzialnej za logistykę."
    ),
    "turkish": (
        "Depo dün geçen hafta gelmesi gereken üç gönderiyi teslim aldı. Her kutuyu kontrol ettik, seri numaralarını not aldık ve lojistik sorumlusuna bir rapor gönderdik."
    ),
    "vietnamese": (
        "Hôm qua kho hàng đã nhận được ba lô hàng đáng lẽ phải đến từ tuần trước. Chúng tôi đã kiểm tra từng thùng, ghi lại số sê-ri và gửi báo cáo cho người phụ trách."
    ),
    "finnish": (
        "Varasto vastaanotti eilen kolme lähetystä, joiden olisi pitänyt saapua viime viikolla. Tarkistimme jokaisen laatikon, kirjasimme sarjanumerot ja lähetimme raportin logistiikasta vastaavalle."
    ),
    "german2": (
        "Die Datenbankverbindung wurde unerwartet geschlossen, während die Sicherungskopie erstellt wurde. Bitte überprüfen Sie die Netzwerkeinstellungen und starten Sie den Hintergrunddienst neu."
    ),
    "greek": (
        "Η αποθήκη παρέλαβε χθες τρεις αποστολές που έπρεπε να είχαν φτάσει την περασμένη εβδομάδα. Ελέγξαμε κάθε κουτί και στείλαμε μια αναφορά."
    ),
    "english_chat": (
        "hey so I tried the thing you said and it kinda worked but then the page went blank?? not sure what I did. can you take another look when you get a sec, no rush lol"
    ),
    "english_legal": (
        "Notwithstanding the foregoing, the indemnifying party shall not be liable for consequential damages arising from unauthorized modifications, except where such modifications were expressly acknowledged in writing."
    ),
    "english_medical": (
        "Echocardiography demonstrated moderate mitral regurgitation with preserved ejection fraction; anticoagulation was discontinued preoperatively and bronchodilators administered."
    ),
}


if __name__ == "__main__":
    for name, text in SAMPLES.items():
        print(f"{name}: {len(text)} chars")
