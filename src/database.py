import os
from contextlib import contextmanager
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, Boolean
from sqlalchemy.orm import declarative_base, sessionmaker

DB_USER = os.getenv("DB_USER") # На нет и суда нет
DB_PASS = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")

DATABASE_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class PipelineRun(Base):
    __tablename__ = "pipeline_run"

    id = Column(Integer, primary_key=True, index=True)
    run_timestamp = Column(DateTime, default=datetime.utcnow, nullable=False) # Странное предупреждение, не нашел как заменить
    dataset_rows = Column(Integer, nullable=False)
    candidate_version = Column(String, nullable=True)
    prod_version = Column(String, nullable=True)
    candidate_rmse = Column(Float, nullable=True)
    prod_rmse = Column(Float, nullable=True)
    is_promoted = Column(Boolean, default=False)
    status = Column(String, nullable=False)


def init_db():
    Base.metadata.create_all(bind=engine)


@contextmanager # похоже на спринг бут из джавы
def get_db_session():
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
