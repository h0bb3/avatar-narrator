# Examples

- `sample_script.txt` — a short narration script (about 18 s of speech).
- `portrait.jpg` — a test portrait so the pipeline can be tried without a picture of your own: Rembrandt van Rijn, *Self-Portrait*, 1659, oil on canvas, National Gallery of Art, Washington (Andrew W. Mellon Collection). The painting is in the public domain. The file is a 768×768 crop of the reproduction on [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Rembrandt_van_Rijn_-_Self-Portrait_-_Google_Art_Project.jpg).

```bash
./narrate --script examples/sample_script.txt --video background.mp4 --image examples/portrait.jpg -o out/demo.mp4
```
