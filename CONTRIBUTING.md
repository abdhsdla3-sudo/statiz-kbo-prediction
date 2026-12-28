# 변경 사항 제출 방법

코드·문서·설정 등 **모든 변경은 PR로 제출**합니다. 저장소의 Write 권한이 있어도 `main`에 직접 push하지 않습니다. 이 규칙은 사람과 AI 코딩 에이전트 모두에게 적용됩니다.

## 작업 순서

1. 최신 `main`에서 별도 작업 브랜치를 만듭니다.
2. 필요한 파일만 수정하고 해당 변경의 검증을 실행합니다.
3. 공개 가능한 파일만 커밋하고 작업 브랜치를 push합니다.
4. `main`을 대상으로 PR을 생성하고 변경 목적과 검증 결과를 작성합니다.
5. PR에서 변경 내용을 검토한 뒤 병합합니다. AI는 명시적인 병합 요청을 받은 경우에만 병합할 수 있습니다.

Windows cmd 예시입니다. `docs/update-guide`는 작업에 맞는 브랜치명으로 바꾸세요.

```cmd
git switch main
git pull --ff-only origin main
git switch -c docs/update-guide
```

수정이 끝나면 공개 검사와 diff 검사를 실행하고, 실제 수정한 파일 경로만 `git add`에 지정합니다.

```cmd
python scripts\check_public_release.py
git diff --check
git add README.md
git diff --cached --check
git commit -m "docs: update guide"
git push -u origin docs/update-guide
gh pr create --base main --head docs/update-guide
```

GitHub 웹 편집에서도 새 브랜치를 만들고 PR을 여는 방식을 선택합니다. 충돌이나 검증 실패가 있으면 작업 브랜치에서 해결합니다.

## 공개할 수 없는 자료

사용했던 데이터는 저작권 때문에 배포할 수 없습니다. 원본·가공 데이터, API 응답, 학습 모델과 manifest, 경기별 예측·제출 결과, 실행 로그, 데이터가 남은 노트북과 압축본을 포함하지 마세요. 실제 API 키와 secret도 금지합니다. PR 본문·댓글·첨부파일에도 같은 규칙이 적용됩니다.

새 파일이 필요한 경우 해당 파일을 검토하고 `.gitignore` 허용 목록에 정확한 경로를 추가합니다. 자세한 제외 범위는 [자료 공개 정책](docs/PUBLICATION.md)을 참고하세요.

## AI에게 작업을 요청할 때

다음 문구를 작업 요청에 포함하면 됩니다.

> 먼저 저장소 루트의 AGENTS.md와 CONTRIBUTING.md를 읽고 따라 주세요. 변경 사항은 별도 브랜치에서 작업한 뒤 main 대상 PR로 제출하고 링크를 알려 주세요. main 직접 push와 별도 요청 없는 PR 병합은 하지 마세요. 사용 데이터와 실제 인증정보는 공개하지 마세요.

다른 도구가 `AGENTS.md`를 자동으로 읽지 않더라도 이 문구로 지침 확인을 요청할 수 있습니다.
