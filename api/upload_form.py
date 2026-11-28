"""限制 multipart 自身的头部与内容，异常时也回收已创建的临时文件。"""

from contextlib import asynccontextmanager

from fastapi import HTTPException
from starlette.formparsers import MultiPartException, MultiPartParser

from api.file_analysis import MAX_FILE_BYTES


class FileTooLarge(MultiPartException):
    pass


class UploadParser(MultiPartParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.owned_files = []

    def on_part_begin(self):
        if self.items:
            raise MultiPartException("Only one file is allowed.")
        super().on_part_begin()
        self.header_bytes = 0
        self.file_bytes = 0

    def count_header(self, count):
        self.header_bytes += count
        if self.header_bytes > 8192:
            raise MultiPartException("Multipart headers too large.")

    def on_header_field(self, data, start, end):
        self.count_header(end - start)
        super().on_header_field(data, start, end)

    def on_header_value(self, data, start, end):
        self.count_header(end - start)
        super().on_header_value(data, start, end)

    def on_headers_finished(self):
        super().on_headers_finished()
        if self._current_part.file is not None:
            self.owned_files.append(self._current_part.file.file)
        if self._current_part.field_name != "file":
            raise MultiPartException("The file field is required.")

    def on_part_data(self, data, start, end):
        self.file_bytes += end - start
        if self.file_bytes > MAX_FILE_BYTES:
            raise FileTooLarge("File exceeds 10 MiB.")
        super().on_part_data(data, start, end)

    def on_end(self):
        self.complete = True


@asynccontextmanager
async def upload_form(request):
    parser = UploadParser(
        request.headers, request.stream(), max_files=1, max_fields=0, max_part_size=1024
    )
    form = None
    try:
        form = await parser.parse()
        if not getattr(parser, "complete", False):
            raise HTTPException(422, "上传表单不完整，请重新上传。")
        yield form
    except FileTooLarge:
        raise HTTPException(413, "文件不能超过 10 MiB。")
    except MultiPartException:
        raise HTTPException(422, "上传表单无效，每次只能上传一个文件，不支持额外字段。")
    finally:
        try:
            if form is not None:
                await form.close()
        finally:
            # 缺失结束分隔符时，文件可能已创建却还未加入 FormData。
            for handle in parser.owned_files:
                handle.close()
