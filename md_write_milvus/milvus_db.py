from typing import List
from utils.log_utils import log
from langchain_core.documents import Document
from langchain_milvus import Milvus, BM25BuiltInFunction
from pymilvus import IndexType, MilvusClient, Function, connections
from pymilvus.client.types import MetricType, DataType, FunctionType
from md_write_milvus.markdown_parser import MarkdownParser
from llm_models.embeddings_model import dashScope_embedding
from utils.env_utils import MILVUS_URI, COLLECTION_NAME

# Milvus向量数据库存储类  （插入数据和检索的类要分开）
class MilvusVectorSave:
    """把新的document数据插入到数据库中"""

    def __init__(self) -> object:
        # 定义一个langchain的Milvus对象（用于保存向量数据及检索）
        self.vector_store_saved: Milvus = None

    # 创建表结构
    def create_collection(self):
        client = MilvusClient(uri=MILVUS_URI)
        # 定义表结构schema
        schema = client.create_schema()
        schema.add_field(field_name='id', datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name='text', datatype=DataType.VARCHAR, max_length=6000, enable_analyzer=True,
                         # 创建中文分词器analyzer_params={"type": "chinese"}
                         # jieba分词器，cnalphanumonly： 只保留数字和字母，特殊符号不作为分词单元
                         analyzer_params={"tokenizer": "jieba", "filter": ["cnalphanumonly"]})
        schema.add_field(field_name='category', datatype=DataType.VARCHAR, max_length=1000)
        schema.add_field(field_name='source', datatype=DataType.VARCHAR, max_length=1000)
        schema.add_field(field_name='filename', datatype=DataType.VARCHAR, max_length=1000)
        schema.add_field(field_name='filetype', datatype=DataType.VARCHAR, max_length=1000)
        schema.add_field(field_name='title', datatype=DataType.VARCHAR, max_length=1000)
        schema.add_field(field_name='category_depth', datatype=DataType.INT64)
        schema.add_field(field_name='sparse', datatype=DataType.SPARSE_FLOAT_VECTOR)
        # 创建dense向量 维度对不上 → Milvus则会拒绝写入，要注意嵌入模型的维度
        schema.add_field(field_name='dense', datatype=DataType.FLOAT_VECTOR, dim=1024)

        # 进行稀疏嵌入的函数 ： 从一个字段中读取原始数据，通过bm25算法，转换为向量，再把稀疏向量存到输出字段
        bm25_function = Function(
            name="text_bm25_emb",  # 函数名（Milvus自带的 不能改）
            input_field_names=["text"],  # 从一个字段中读取原始数据
            output_field_names=["sparse"],  # 通过函数处理后的向量，存储到输出字段中
            function_type=FunctionType.BM25,  # 函数类型
        )
        # 添加bm25_function函数到schema中
        schema.add_function(bm25_function)
        # 配置索引，方便检索
        index_params = client.prepare_index_params()
        # 稀疏向量索引
        index_params.add_index(
            field_name="sparse",  # 为sparse字段添加索引（根据表结构来定义自己的索引字段）
            index_name="sparse_inverted_index",  # 索引名称（自定义）
            index_type="SPARSE_INVERTED_INDEX",  # 稀疏向量的倒排索引类型(通常固定)
            metric_type="BM25",  # 度量类型(通常固定)
            params={ # 调优参数
                "inverted_index_algo": "DAAT_MAXSCORE",  # 构建和查询索引的算法。（通常固定），此算法为默认的最高得分算法
                "bm25_k1": 1.2,  # 范围：[1.2 ~ 2.0]，控制词频的饱和度
                "bm25_b": 0.75  # 范围：[0.5 ~ 1.0]，控制文档长度的饱和度，表示是否归一化处理，0.75为默认值
            },
        )
        # 密集向量索引 IndexType.HNSW + MetricType.IP 适合中等规模向量检索
        index_params.add_index(
            field_name="dense", # 为dense字段添加索引（根据表结构来定义自己的索引字段）
            index_name="dense_inverted_index",  # 索引名称（自定义）
            index_type=IndexType.HNSW,  # 一种基于图的近似最近邻搜索算法，适合高维度（超过512维）向量检索
            metric_type=MetricType.IP, # 相似度的度量方式 IP(Inner Product): 内积(归一化后等价于余弦相似度计算)   L2: 欧式距离
            params={ # 对算法调优的参数：
                "M": 16,  # M（4~64） :邻接节点数，最多可以连接多少个附近的点,值越大，搜索精度越高，同时也很占用显存，搜索越慢。值越小，搜索速度越快
                "efConstruction": 64 # efConstruction（50~200）: 搜索范围，搜索范围越大，搜索时间越长，同时也会占用显存，搜索精度越高。值越小，搜索速度越快。根据向量数据库的数据量来确定，数据越多肯定要扩大搜索范围
            }
        )

        # 表存在，进行删除
        # if COLLECTION_NAME in client.list_collections():
        #     # 必须先释放collection， 再删除索引，再删除collection
        #     client.release_collection(collection_name=COLLECTION_NAME)
        #     # 删除索引
        #     client.drop_index(collection_name=COLLECTION_NAME, index_name='sparse_inverted_index')
        #     client.drop_index(collection_name=COLLECTION_NAME, index_name='dense_inverted_index')
        #     # 删除collection
        #     client.drop_collection(collection_name=COLLECTION_NAME)
        if COLLECTION_NAME not in client.list_collections():
            client.create_collection(
                collection_name=COLLECTION_NAME,
                schema=schema,
                index_params=index_params # 创建索引
            )

    def create_connection(self):
        """创建一个Connection： 通过milvus + langchain的方式。需安装pip install langchain-milvus"""
        # Milvus里的text_field: str = TEXT_FIELD,参数会默认为text，把Document中的page_content字段作为text字段，metadata元数据则会自动添加到向量数据库中
        log.info("正在初始化LangChain Milvus对象...")
        self.vector_store_saved = Milvus(
            embedding_function=dashScope_embedding, # 阿里千问的密集嵌入模型
            collection_name=COLLECTION_NAME, # 表名
            builtin_function=BM25BuiltInFunction(), # （langchain_milvus内置）创建一个稀疏嵌入模型BM25BuiltInFunction对象
            vector_field=['dense', 'sparse'], # 向量字段 dense：密集向量字段  sparse：稀疏向量字段 （字段顺序根据定义的嵌入模型参数顺序）
            consistency_level="Strong", # 数据一致性级别 有4种级别： Strong(写入立马可读，最高一致性)、Bounded(允许一定时间的延迟，之后保证一致)、Session(保证当前客户端回话内能读到自己的写入，其他可能有延迟)、Eventual(不保证立即一致，最终会同步（延迟最低，性能最高）)
            auto_id=True, # 是否自动生成id
            connection_args={ # 连接参数
                "uri": MILVUS_URI
            },
        )
        log.info("LangChain Milvus初始化完成！")
    # 添加数据
    def add_documents(self, datas: List[Document]):
        """把新的document保存到Milvus中"""
        # self.vector_store_saved.add_documents(datas)
        """把新的document保存到Milvus中，分批次插入（千问text-embedding-v4嵌入模型限制：每批≤10条）"""
        # 每次只插入 10 条
        batch_size = 10
        for i in range(0, len(datas), batch_size):
            batch = datas[i:i + batch_size]
            self.vector_store_saved.add_documents(batch)
            log.info(f"✅ 已插入 {len(batch)} 条数据，总计进度：{i + len(batch)}/{len(datas)}")


if __name__ == '__main__':
    # 解析文件内容
    file_path = r'D:\Project\PythonProject\RAG_PROJECT\datas\md\tech_report_0tfhhamx.md'
    parser = MarkdownParser() # 创建解析器对象
    docs = parser.parse_markdown_to_documents(file_path) # 解析文件内容

    # 写入Milvus数据库
    mv = MilvusVectorSave()
    mv.create_collection() # 创建表结构
    mv.create_connection() # 创建连接
    mv.add_documents(docs) # 添加数据
    # 获取milvus对象
    client = mv.vector_store_saved.client
    # 得到表结构
    desc_collection = client.describe_collection(
        collection_name=COLLECTION_NAME
    )
    print('表结构是: ', desc_collection)

    # 得到当前表的，所有的索引名称
    indexNameList = client.list_indexes(
        collection_name=COLLECTION_NAME
    )
    print('表中的所有索引：', indexNameList)

    if indexNameList:
        for i in indexNameList:
            # 得到索引的描述
            desc_index = client.describe_index(
                collection_name=COLLECTION_NAME,
                index_name=i
            )
            print(desc_index)

    # 测试过滤查询
    result = client.query(
        collection_name=COLLECTION_NAME,
        filter="category == 'Title'",  # 查询metaData元数据中 category == 'Title' 的所有数据
        # 搜索结果中返回的字段,
        # Milvus 不允许在 output_fields 中返回稀疏向量字段（sparse）的原始数据。
        # 稀疏向量是专门用于索引和搜索的内部字段，不支持作为原始数据被检索输出。
        output_fields=['text', 'category', 'filename']  # 指定返回的字段
    )

    print('测试 过滤查询的结果是: ', result)
