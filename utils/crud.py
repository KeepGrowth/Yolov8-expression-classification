import pandas as pd
import pymysql
from dbutils.pooled_db import PooledDB
from datetime import datetime


class DetectionDB:
    def __init__(self, host, user, password, database, port=3306):
        """
        初始化数据库连接池
        """
        self.pool = PooledDB(
            creator=pymysql,  # 使用 pymysql 作为数据库连接模块
            host=host,
            port=port,
            user=user,
            password=password,
            database=database,
            charset='utf8mb4',
            autocommit=False  # 默认不自动提交，需手动 commit
        )

    def _get_connection(self):
        return self.pool.connection()

    # --- 增 (Create) ---
    def add_record(self, class_name, file_type, file_path, quantity, detection_time):
        """
        插入一条检测记录
        """
        sql = """
        INSERT INTO detection_records (class_name, file_type, file_path, quantity, detection_time)
        VALUES (%s, %s, %s, %s, %s)
        """
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute(sql, (class_name, file_type, file_path, quantity, detection_time))
            conn.commit()
            print(f"✅ 成功插入记录: {class_name}")
        except Exception as e:
            conn.rollback()
            print(f"❌ 插入失败: {e}")
        finally:
            conn.close()

    # --- 查 (Read) ---
    def get_all_records(self):
        """
        查询所有记录，返回 Pandas DataFrame
        """
        sql = "SELECT * FROM detection_records"
        conn = self._get_connection()
        try:
            # 使用 pandas 的 read_sql 直接读取，这不需要 sqlalchemy
            df = pd.read_sql(sql, conn)
            return df
        except Exception as e:
            print(f"❌ 查询失败: {e}")
            return None
        finally:
            conn.close()

    def get_records_by_class(self, class_name):
        """
        根据类名查询记录
        """
        sql = "SELECT * FROM detection_records WHERE class_name = %s"
        conn = self._get_connection()
        try:
            with conn.cursor(pymysql.cursors.DictCursor) as cursor:
                cursor.execute(sql, (class_name,))
                result = cursor.fetchall()
                return result
        finally:
            conn.close()

    # --- 改 (Update) ---
    def update_quantity(self, record_id, new_quantity):
        """
        更新指定ID记录的数量
        """
        sql = "UPDATE detection_records SET quantity = %s WHERE id = %s"
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute(sql, (new_quantity, record_id))
            conn.commit()
            if cursor.rowcount > 0:
                print(f"✅ ID {record_id} 更新成功")
            else:
                print(f"⚠️ ID {record_id} 不存在或未更改")
        except Exception as e:
            conn.rollback()
            print(f"❌ 更新失败: {e}")
        finally:
            conn.close()

    # --- 删 (Delete) ---
    def delete_record(self, record_id):
        """
        删除指定ID的记录
        """
        sql = "DELETE FROM detection_records WHERE id = %s"
        conn = self._get_connection()
        try:
            with conn.cursor() as cursor:
                cursor.execute(sql, (record_id,))
            conn.commit()
            if cursor.rowcount > 0:
                print(f"🗑️ ID {record_id} 删除成功")
            else:
                print(f"⚠️ ID {record_id} 不存在")
        except Exception as e:
            conn.rollback()
            print(f"❌ 删除失败: {e}")
        finally:
            conn.close()


# --- 使用示例 ---
if __name__ == '__main__':
    # 初始化数据库连接 (请替换为你的实际配置)
    db = DetectionDB(host='192.168.1.86', user='root', password='mysql_bhjbrr', database='yolov8_records')

    # 1. 增加数据
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    db.add_record('Person', 'jpg', '/data/images/001.jpg', 5, now)

    # 2. 查询数据 (转为 Pandas)
    print("--- 所有记录 ---")
    df = db.get_all_records()
    print(df)

    # 3. 修改数据 (假设刚才插入的ID是1)
    db.update_quantity(1, 10)

    # 4. 删除数据
    # db.delete_record(1)
