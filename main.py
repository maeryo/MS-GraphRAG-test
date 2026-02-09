"""
Neo4j 지식그래프 구축 앱
========================
비정형 텍스트(input/input.txt)를 읽어서 LLM으로 엔티티/관계를 추출한 후
Neo4j에 지식그래프로 저장합니다.

사용법:
    1. .env.example을 .env로 복사 후 실제 값 입력
    2. input/input.txt에 텍스트 배치
    3. uv run main.py
"""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.llm import OpenAILLM

# ──────────────────────────────────────────────
# 설정 로드
# ──────────────────────────────────────────────
load_dotenv()

REQUIRED_ENV_VARS = [
    "NEO4J_URI",
    "NEO4J_USERNAME",
    "NEO4J_PASSWORD",
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "LLM_MODEL_NAME",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY",
    "EMBEDDING_MODEL_NAME",
]


def check_env_vars() -> None:
    """필수 환경 변수가 설정되어 있는지 확인합니다."""
    missing = [var for var in REQUIRED_ENV_VARS if not os.environ.get(var)]
    if missing:
        print(f"[오류] 다음 환경 변수가 설정되지 않았습니다: {', '.join(missing)}")
        print("       .env.example을 .env로 복사한 후 실제 값을 입력해주세요.")
        sys.exit(1)


# ──────────────────────────────────────────────
# 스키마 정의 (도메인에 맞게 수정 가능)
# ──────────────────────────────────────────────
NODE_TYPES = [
    {
        "label": "Person",
        "description": "국회의원, 위원장, 장관, 증인, 참고인, 검사, 수사관, 정치인 등 인물",
        "properties": [
            {"name": "name", "type": "STRING"},
            {"name": "role", "type": "STRING", "description": "직책/역할 (위원장, 위원, 증인, 참고인, 검사 등)"},
        ],
        "additional_properties": True,
    },
    {
        "label": "PoliticalParty",
        "description": "정당 (더불어민주당, 국민의힘 등)",
        "properties": [{"name": "name", "type": "STRING"}],
        "additional_properties": True,
    },
    {
        "label": "Committee",
        "description": "국회 위원회 (법제사법위원회 등)",
        "properties": [{"name": "name", "type": "STRING"}],
        "additional_properties": True,
    },
    {
        "label": "GovernmentBody",
        "description": "정부 부처, 검찰청, 경찰청, 법원, 수사기관 등 국가기관",
        "properties": [{"name": "name", "type": "STRING"}],
        "additional_properties": True,
    },
    {
        "label": "Legislation",
        "description": "법률, 법안, 개정안, 법 조항 (국회법, 국회선진화법, 정치자금법, 검찰개혁법안 등)",
        "properties": [{"name": "name", "type": "STRING"}],
        "additional_properties": True,
    },
    {
        "label": "LegalCase",
        "description": "수사 사건, 재판, 의혹 (관봉권 띠지 사건, 대북송금 사건, 이화영 사건 등)",
        "properties": [{"name": "name", "type": "STRING"}],
        "additional_properties": True,
    },
    {
        "label": "Hearing",
        "description": "청문회, 회의 (검찰개혁 입법청문회, 긴급현안 청문회 등)",
        "properties": [{"name": "name", "type": "STRING"}],
        "additional_properties": True,
    },
    {
        "label": "Evidence",
        "description": "증거물, 압수물 (관봉권, 관봉권 띠지, 현금, 녹취록 등)",
        "properties": [{"name": "name", "type": "STRING"}],
        "additional_properties": True,
    },
]

RELATIONSHIP_TYPES = [
    {"label": "BELONGS_TO", "description": "소속 관계 (의원→정당, 검사→검찰청 등)"},
    {"label": "MEMBER_OF", "description": "위원회 소속 (의원→위원회)"},
    {"label": "CHAIRS", "description": "위원장으로서 회의를 주재한다"},
    {"label": "TESTIFIES_AT", "description": "증인/참고인으로 출석하여 증언한다"},
    {"label": "PROPOSES", "description": "법안을 발의하거나 제안한다"},
    {"label": "DISCUSSES", "description": "법안, 사건, 정책 등을 논의하거나 질의한다"},
    {"label": "SUPPORTS", "description": "법안이나 주장을 지지한다"},
    {"label": "OPPOSES", "description": "법안이나 주장을 반대한다"},
    {"label": "INVESTIGATES", "description": "사건을 수사하거나 조사한다"},
    {"label": "INVOLVED_IN", "description": "사건이나 의혹에 연루되어 있다"},
    {"label": "RELATED_TO", "description": "일반적인 관련 관계"},
    {"label": "PART_OF", "description": "상위 조직이나 기관에 속한다"},
    {"label": "REFERS_TO", "description": "법 조항이나 증거를 언급하거나 인용한다"},
    {"label": "MANAGES", "description": "증거물이나 압수물을 관리한다"},
]

PATTERNS = [
    # 인물 관계
    ("Person", "BELONGS_TO", "PoliticalParty"),
    ("Person", "MEMBER_OF", "Committee"),
    ("Person", "CHAIRS", "Committee"),
    ("Person", "CHAIRS", "Hearing"),
    ("Person", "BELONGS_TO", "GovernmentBody"),
    ("Person", "TESTIFIES_AT", "Hearing"),
    ("Person", "DISCUSSES", "Legislation"),
    ("Person", "DISCUSSES", "LegalCase"),
    ("Person", "PROPOSES", "Legislation"),
    ("Person", "SUPPORTS", "Legislation"),
    ("Person", "OPPOSES", "Legislation"),
    ("Person", "INVESTIGATES", "LegalCase"),
    ("Person", "INVOLVED_IN", "LegalCase"),
    ("Person", "MANAGES", "Evidence"),
    ("Person", "RELATED_TO", "Person"),
    ("Person", "REFERS_TO", "Legislation"),
    ("Person", "REFERS_TO", "Evidence"),
    # 조직 관계
    ("Committee", "PART_OF", "GovernmentBody"),
    ("GovernmentBody", "PART_OF", "GovernmentBody"),
    ("GovernmentBody", "INVESTIGATES", "LegalCase"),
    # 청문회/사건 관계
    ("Hearing", "DISCUSSES", "Legislation"),
    ("Hearing", "DISCUSSES", "LegalCase"),
    ("LegalCase", "RELATED_TO", "LegalCase"),
    ("LegalCase", "REFERS_TO", "Evidence"),
    ("LegalCase", "REFERS_TO", "Legislation"),
    ("Evidence", "RELATED_TO", "LegalCase"),
    # 법안 관계
    ("Legislation", "RELATED_TO", "Legislation"),
]


# ──────────────────────────────────────────────
# 입력 파일 읽기
# ──────────────────────────────────────────────
INPUT_FILE = Path("input/input.txt")


def read_input_text() -> str:
    """input/input.txt 파일을 읽어서 텍스트를 반환합니다."""
    if not INPUT_FILE.exists():
        print(f"[오류] 입력 파일을 찾을 수 없습니다: {INPUT_FILE}")
        sys.exit(1)

    text = INPUT_FILE.read_text(encoding="utf-8").strip()
    if not text:
        print(f"[오류] 입력 파일이 비어 있습니다: {INPUT_FILE}")
        sys.exit(1)

    print(f"[정보] 입력 파일 로드 완료: {INPUT_FILE} ({len(text)} 글자)")
    return text


# ──────────────────────────────────────────────
# 파이프라인 구성 및 실행
# ──────────────────────────────────────────────
async def build_knowledge_graph(text: str) -> None:
    """텍스트에서 엔티티/관계를 추출하여 Neo4j에 지식그래프를 구축합니다."""

    # Neo4j 드라이버
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    )

    # Neo4j 연결 확인
    try:
        driver.verify_connectivity()
        print("[정보] Neo4j 연결 성공")
    except Exception as e:
        print(f"[오류] Neo4j 연결 실패: {e}")
        driver.close()
        sys.exit(1)

    # LLM 초기화 (OpenAI 호환 API)
    llm = OpenAILLM(
        model_name=os.environ["LLM_MODEL_NAME"],
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ["LLM_API_KEY"],
        model_params={
            "temperature": 0,
            "max_tokens": 4000,
            "response_format": {"type": "json_object"},
        },
    )
    print(f"[정보] LLM 초기화 완료: {os.environ['LLM_MODEL_NAME']}")

    # 임베딩 초기화 (OpenAI 호환 API)
    embedder = OpenAIEmbeddings(
        model=os.environ["EMBEDDING_MODEL_NAME"],
        base_url=os.environ["EMBEDDING_BASE_URL"],
        api_key=os.environ["EMBEDDING_API_KEY"],
    )
    print(f"[정보] Embedder 초기화 완료: {os.environ['EMBEDDING_MODEL_NAME']}")

    # SimpleKGPipeline 구성
    kg_builder = SimpleKGPipeline(
        llm=llm,
        driver=driver,
        embedder=embedder,
        schema={
            "node_types": NODE_TYPES,
            "relationship_types": RELATIONSHIP_TYPES,
            "patterns": PATTERNS,
        },
        from_pdf=False,
        on_error="IGNORE",
        perform_entity_resolution=True,
    )
    print("[정보] SimpleKGPipeline 구성 완료")

    # 파이프라인 실행
    print("[정보] 지식그래프 구축 시작...")
    try:
        result = await kg_builder.run_async(text=text)
        print("[완료] 지식그래프 구축이 완료되었습니다!")
        print(f"[결과] {result}")
    except Exception as e:
        print(f"[오류] 파이프라인 실행 중 오류 발생: {e}")
        raise
    finally:
        driver.close()
        print("[정보] Neo4j 연결 종료")


# ──────────────────────────────────────────────
# 메인 엔트리포인트
# ──────────────────────────────────────────────
def main() -> None:
    print("=" * 50)
    print("  Neo4j 지식그래프 구축 앱")
    print("=" * 50)

    # 환경 변수 확인
    check_env_vars()

    # 입력 텍스트 읽기
    text = read_input_text()

    # 지식그래프 구축 실행
    asyncio.run(build_knowledge_graph(text))


if __name__ == "__main__":
    main()
