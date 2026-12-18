"""Telegram бот пересылает голос на отдельный HTTP-сервер, не классифицируя локально."""
import os,logging,io,httpx
from telegram import Update
from telegram.ext import Application,CommandHandler,MessageHandler,ContextTypes,filters

SERVER_URL=os.getenv('SERVER_URL','http://127.0.0.1:8000').rstrip('/')
API_KEY=os.getenv('VOICE_API_KEY','')
LABELS={'urgent':'Срочно / высокий приоритет','not_urgent':'Не срочно / обычный приоритет'}
async def start(update:Update,context:ContextTypes.DEFAULT_TYPE):
 await update.message.reply_text('Отправьте голосовое сообщение на английском (до 120 секунд). Это учебный прототип, не используйте его для экстренных ситуаций.')
async def voice(update:Update,context:ContextTypes.DEFAULT_TYPE):
 v=update.message.voice
 if v.duration>120 or (v.file_size and v.file_size>20_000_000):
  await update.message.reply_text('Превышен лимит: 120 секунд и 20 МБ.');return
 try:
  telegram_file=await context.bot.get_file(v.file_id);buf=io.BytesIO();await telegram_file.download_to_memory(buf);raw=buf.getvalue()
  async with httpx.AsyncClient(timeout=180) as client:
   response=await client.post(SERVER_URL+'/predict',files={'file':('voice.ogg',raw,'audio/ogg')},headers={'X-API-Key':API_KEY});response.raise_for_status();result=response.json()
  await update.message.reply_text(f"Класс: {LABELS[result['label']]}\nРаспознано: {result['transcript']}\n\nУчебная модель может ошибаться — при необходимости проверьте вручную.")
 except Exception:
  logging.exception('Ошибка обработки сообщения');await update.message.reply_text('Не удалось обработать аудио. Попробуйте ещё раз.')
if __name__=='__main__':
 token=os.getenv('TELEGRAM_BOT_TOKEN')
 if not token:raise SystemExit('Установите TELEGRAM_BOT_TOKEN в переменной окружения')
 app=Application.builder().token(token).build();app.add_handler(CommandHandler('start',start));app.add_handler(MessageHandler(filters.VOICE,voice));app.run_polling()
