$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open("d:\Varuna ai\Edge AI Software Business India.docx")
$doc.SaveAs("d:\Varuna ai\Edge AI Software Business India.txt", 2)
$doc.Close()
$word.Quit()
