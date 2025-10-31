@echo off
echo Compiling LaTeX document...
echo.

:: First compilation
echo Step 1: First pdflatex compilation
pdflatex "1972-2024年非洲城市扩张类型和驱动力分析.tex"
if errorlevel 1 (
    echo Error in first pdflatex compilation
    pause
    exit /b 1
)

:: Bibliography compilation
echo Step 2: Bibliography compilation
bibtex "1972-2024年非洲城市扩张类型和驱动力分析"
if errorlevel 1 (
    echo Warning: Bibliography compilation failed or no citations found
)

:: Second compilation
echo Step 3: Second pdflatex compilation
pdflatex "1972-2024年非洲城市扩张类型和驱动力分析.tex"
if errorlevel 1 (
    echo Error in second pdflatex compilation
    pause
    exit /b 1
)

:: Third compilation (for cross-references)
echo Step 4: Third pdflatex compilation
pdflatex "1972-2024年非洲城市扩张类型和驱动力分析.tex"
if errorlevel 1 (
    echo Error in third pdflatex compilation
    pause
    exit /b 1
)

echo.
echo Compilation completed successfully!
echo Output file: 1972-2024年非洲城市扩张类型和驱动力分析.pdf
echo.

:: Clean up auxiliary files
echo Cleaning up auxiliary files...
del *.aux *.log *.bbl *.blg *.toc *.lof *.lot *.out *.fls *.fdb_latexmk 2>nul

echo Done!
pause