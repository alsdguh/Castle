import streamlit as st
import os
import tempfile
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. 웹페이지 기본 설정
st.set_page_config(page_title="캐슬(Castle) 전문가 AI", page_icon="⚔️")
st.title("⚔️ 웹툰 '캐슬' 승패 예측 & 분석 에이전트")

# 2. 사이드바: API 키 입력 및 데이터 관리
with st.sidebar:
    st.header("설정")
    openai_api_key = st.text_input("OpenAI API Key를 입력하세요", type="password")
    st.info("이 키는 브라우저 세션에만 임시 저장됩니다.")
    
    # 데이터 리셋 버튼 (새로운 내용을 txt에 넣었을 때 누름)
    if st.button("데이터 다시 로드 (DB 초기화)"):
        st.cache_resource.clear()
        st.success("캐시가 삭제되었습니다. 새로고침 됨!")

# 3. 데이터 로드 및 벡터 DB 생성 함수 (캐싱 적용: 속도 향상)
@st.cache_resource
def process_documents(api_key):
    # castle_data.txt 파일이 있는지 확인
    file_path = "castle_data.txt"
    if not os.path.exists(file_path):
        return None
    
    # 텍스트 로드
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()

    # 텍스트 분할
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    # 임베딩 및 벡터 DB 저장
    vectorstore = Chroma.from_documents(
        documents=splits, 
        embedding=OpenAIEmbeddings(api_key=api_key)
    )
    return vectorstore

# 4. RAG 체인 생성 함수
def get_rag_chain(vectorstore, api_key):
    llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=api_key)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    system_prompt = (
        "당신은 느와르 웹툰 '캐슬'의 세계관 및 전투력 분석 전문가입니다. "
        "아래 제공된 [Context]를 바탕으로 사용자의 질문에 답하세요.\n\n"
        "지침:\n"
        "1. '가상 대결(vs)'이나 '승패 예측' 질문이라면, 각 캐릭터의 스펙(기술, 피지컬, 전적)을 비교 분석한 뒤 논리적으로 승자를 예측하세요.\n"
        "2. [Context]에 없는 내용이라 답을 모를 경우, '학습된 데이터에 해당 내용이 없어 답변하기 어렵습니다'라고 솔직하게 말하세요.\n"
        "3. 답변은 한국어로, 웹툰 팬들이 좋아하는 분석적인 어조를 사용하세요.\n\n"
        "[Context]:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    return rag_chain

# 5. 메인 로직: 채팅 인터페이스
if not openai_api_key:
    st.warning("왼쪽 사이드바에 OpenAI API Key를 먼저 입력해주세요.")
    st.stop()

# 파일 확인
if not os.path.exists("castle_data.txt"):
    st.error("폴더에 'castle_data.txt' 파일이 없습니다! 파일을 생성하고 내용을 채워주세요.")
    st.stop()

# 벡터 DB 로드 (최초 1회만 실행됨)
with st.spinner("데이터 분석 중... (최초 1회만 실행됩니다)"):
    try:
        vectorstore = process_documents(openai_api_key)
    except Exception as e:
        st.error(f"오류 발생: {e}")
        st.stop()

# 채팅 기록 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []

# 이전 대화 내용 표시
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 사용자 입력 처리
if user_input := st.chat_input("질문을 입력하세요 (예: 김신 vs 백도찬 누가 이길까?)"):
    # 1. 사용자 메시지 표시
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. AI 답변 생성 및 표시
    with st.chat_message("assistant"):
        chain = get_rag_chain(vectorstore, openai_api_key)
        
        with st.spinner("분석 중..."):
            response = chain.invoke({"input": user_input})
            answer = response['answer']
            
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})