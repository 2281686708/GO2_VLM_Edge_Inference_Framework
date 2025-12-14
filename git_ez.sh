#!/bin/bash
# ---------------------------------------------
# 自动化 Git 提交与推送脚本
# 用法：./git_push.sh "你的提交说明"
# ---------------------------------------------

# 1. 检查是否传入提交信息
if [ -z "$1" ]; then
  echo "❌ 请在命令后添加提交说明，例如："
  echo "   ./git_push.sh \"update project plan\""
  exit 1
fi

# 2. 输出当前工作目录
echo "📁 当前目录: $(pwd)"

# 3. 确认这是一个 git 仓库
if [ ! -d .git ]; then
  echo "⚙️  初始化 Git 仓库..."
  git init
fi

# 4. 添加所有改动
echo "➕ 添加修改..."
git add .

# 5. 提交改动
echo "💬 提交: $1"
git commit -m "$1"

# 6. 检查远程仓库是否存在
REMOTE_URL=$(git remote get-url origin 2>/dev/null)
if [ -z "$REMOTE_URL" ]; then
  echo "🌐 未检测到远程仓库，请输入 GitHub 仓库地址（例如：https://github.com/你的用户名/GO2_VLM.git）："
  read REPO_URL
  git remote add origin "$REPO_URL"
fi

# 7. 推送到远程仓库
echo "🚀 推送到 GitHub..."
git push -u origin main

# 8. 完成
echo "✅ 提交与推送完成！"
